import re
import os
import numpy as np
from tqdm import tqdm
import json
from embodiedbench.envs.eb_navigation.EBNavEnv import EBNavigationEnv, ValidEvalSets
from embodiedbench.memory.simple_sas_memory import SimpleSASMemory
from embodiedbench.planner.nav_planner import EBNavigationPlanner
from embodiedbench.evaluator.summarize_result import average_json_values
import sys
import warnings

from time import sleep

from embodiedbench.evaluator.config.system_prompts import eb_navigation_system_prompt
from embodiedbench.evaluator.config.eb_navigation_example import examples
from embodiedbench.main import logger

system_prompt = eb_navigation_system_prompt
examples = examples

class EB_NavigationEvaluator():
    def __init__(self, config):

        self.model_name = config['model_name']
        self.eval_sets = config["eval_sets"]
        self.eval_set = None
        self.config = config

        self.env = None
        self.planner = None

    def _sas_memory_config(self):
        sas_cfg = self.config.get("sas_memory", {}) or {}
        if hasattr(sas_cfg, "items"):
            return {key: sas_cfg[key] for key in sas_cfg if sas_cfg[key] is not None}
        return {key: value for key, value in dict(sas_cfg).items() if value is not None}

    def _sas_memory_enabled(self):
        return bool(self._sas_memory_config().get("enabled", False))

    def _episode_idx(self):
        if not len(self.env.selected_indexes):
            return self.env._current_episode_num
        return self.env.selected_indexes[self.env._current_episode_num - 1] + 1

    def _create_sas_memory(self):
        if not self._sas_memory_enabled():
            return None

        sas_cfg = self._sas_memory_config()
        memory_dir = sas_cfg.get("memory_dir", "memory")
        if not os.path.isabs(memory_dir):
            memory_dir = os.path.join(self.env.log_path, memory_dir)
        return SimpleSASMemory(
            memory_dir=memory_dir,
            config=sas_cfg,
        )

    def _set_planner_memory_context(self, sas_memory):
        if sas_memory is None:
            return
        try:
            memory_context = sas_memory.build_retrieved_memory_context()
            self.planner.set_memory_context(
                memory_context.get("prompt", ""),
                memory_context.get("memory_image_path"),
            )
        except Exception as e:
            logger.warning(f"Failed to retrieve SAS memory: {e}")
            self.planner.set_memory_context("", None)

    def _observe_sas_transition(self, sas_memory, info, img_path):
        if sas_memory is None:
            return
        try:
            sas_memory.observe_transition(
                action_id=info["action_id"],
                action_name=info.get("action_description", ""),
                new_image_path=img_path,
                info=info,
            )
        except Exception as e:
            raise RuntimeError("SAS memory is enabled but failed to update.") from e

    def save_episode_metric(self, episode_info):
        episode_idx = self.env._current_episode_num if not len(self.env.selected_indexes) else self.env.selected_indexes[self.env._current_episode_num - 1] + 1
        filename = 'episode_{}_final_res.json'.format(episode_idx)
        res_path = os.path.join(self.env.log_path, 'results')
        if not os.path.exists(res_path):
            os.makedirs(res_path)
        with open(os.path.join(res_path, filename), 'w', encoding='utf-8') as f:
            json.dump(episode_info, f, ensure_ascii=False)

    def evaluate_main(self):

        valid_eval_sets = self.config.get('eval_sets', ValidEvalSets)
        self.eval_sets = list(valid_eval_sets)
        if type(self.eval_sets) == list and len(self.eval_sets) == 0:
            self.eval_sets = ValidEvalSets
            
        for eval_set in self.eval_sets:
            if self.env is not None:
                self.env.close()
            self.eval_set = eval_set
            logger.info(f'Current eval set: {eval_set}')
            exp_name = f"{self.model_name.split('/')[-1]}_{self.config['exp_name']}/{eval_set}" if len(self.config['exp_name']) else f"{self.model_name.split('/')[-1]}/{eval_set}"

            self.env = EBNavigationEnv(eval_set=self.eval_set, down_sample_ratio=self.config['down_sample_ratio'], 
                                   exp_name=exp_name, multiview=self.config['multiview'], boundingbox=self.config['detection_box'], 
                                   multistep = self.config['multistep'], resolution = self.config['resolution'])

            self.planner = EBNavigationPlanner(model_name=self.model_name, model_type = self.config['model_type'], 
                                           actions = self.env.language_skill_set, system_prompt = system_prompt, 
                                           examples = examples, n_shot=self.config['n_shots'], obs_key='head_rgb', 
                                           chat_history=self.config['chat_history'], language_only=self.config['language_only'], 
                                           multiview=self.config['multiview'], multistep = self.config['multistep'], 
                                           visual_icl = self.config['visual_icl'], truncate=self.config.get('truncate', False))
            
            self.evaluate()
            average_json_values(os.path.join(self.env.log_path, 'results'), selected_key = None)
            with open(os.path.join(self.env.log_path, 'config.txt'), 'w') as f:
                f.write(str(self.config))

    def evaluate(self):
        progress_bar = tqdm(total=self.env.number_of_episodes, desc="Episodes")
        sas_memory = self._create_sas_memory()
        while self.env._current_episode_num < self.env.number_of_episodes:
            logger.info(f"Evaluating episode {self.env._current_episode_num} ...")
            episode_info = {'reward': []}
            obs = self.env.reset()
            img_path = self.env.save_image(obs)
            user_instruction = self.env.episode_language_instruction
            print(f"Instruction: {user_instruction}")
            self.planner.reset()
            if sas_memory is not None:
                try:
                    sas_memory.start_episode(
                        instruction=user_instruction,
                        image_path=img_path,
                        episode_id=self._episode_idx(),
                    )
                except Exception as e:
                    raise RuntimeError(
                        "SAS memory is enabled but failed to start. "
                        "Check the CLIP model and image path."
                    ) from e
            done = False
            step_failures = 0
            max_step_retries = int(os.environ.get("EMBODIEDBENCH_MAX_STEP_RETRIES", "2"))
            while not done:
                try:
                    self._set_planner_memory_context(sas_memory)
                    action, reasoning = self.planner.act(img_path, user_instruction)
                    step_failures = 0
                    print(f"Planner Output Action: {action}")
                    reasoning = json.loads(reasoning)
                    if type(action) == list:
                        for i, action_single in enumerate( action[:min(self.env._max_episode_steps - self.env._current_step + 1, len(action))] ):
                            if i==0:
                                obs, reward, done, info = self.env.step(action_single,reasoning,1)
                            else:
                                obs, reward, done, info = self.env.step(action_single,reasoning,0)
                            print(f"Executed action: {action_single}, Task success: {info['task_success']}")
                            logger.debug(f"reward: {reward}")
                            logger.debug(f"terminate: {done}\n")
                            self.planner.update_info(info)
                            img_path = self.env.save_image(obs)
                            episode_info['reward'].append(reward)
                            self._observe_sas_transition(sas_memory, info, img_path)

                            if done==True:
                                break

                            if info['last_action_success'] == 0:
                                # stop for replanning
                                print('invalid action, start replanning')
                                break
                    else:
                        obs, reward, done, info = self.env.step(action, reasoning, 1)
                        print(f"Executed action: {action}, Task success: {info['task_success']}")
                        logger.debug(f"reward: {reward}")
                        logger.debug(f"terminate: {done}\n")
                        self.planner.update_info(info)
                        img_path = self.env.save_image(obs)
                        episode_info['reward'].append(reward)
                        self._observe_sas_transition(sas_memory, info, img_path)

                except Exception as e:
                    step_failures += 1
                    logger.exception(
                        "Planner step failed (%s/%s retries used)",
                        step_failures,
                        max_step_retries,
                    )
                    if step_failures > max_step_retries:
                        raise RuntimeError(
                            f"Planner failed {step_failures} consecutive times; "
                            "stopping this run instead of retrying forever."
                        ) from e
                    sleep(1)
                    print(e)
                    print(f"retrying ({step_failures}/{max_step_retries})...")


            # evaluation metrics
            episode_info['instruction'] = user_instruction
            episode_info['reward'] = np.mean(episode_info['reward'])
            episode_info['task_success'] = info['task_success']
            # episode_info["task_progress"] = info['task_progress']
            # episode_info['subgoal_reward'] = info['subgoal_reward']
            episode_info['num_steps'] = info["env_step"]
            episode_info['planner_steps'] = self.planner.planner_steps
            episode_info['planner_output_error'] = self.planner.output_json_error
            # episode_info["num_invalid_actions"] = info["num_invalid_actions"]
            # episode_info["num_invalid_action_ratio"] = info["num_invalid_actions"] / info["env_step"]
            episode_info["episode_elapsed_seconds"] = info["episode_elapsed_seconds"]
            store_episode_result_memory = getattr(
                getattr(self.planner, "model", None),
                "store_episode_result_memory",
                None,
            )
            if callable(store_episode_result_memory):
                try:
                    store_episode_result_memory(episode_info)
                except Exception as e:
                    logger.warning(f"Failed to store episode result memory: {e}")
            self.save_episode_metric(episode_info)
            progress_bar.update()

    def check_config_valid(self):
        if self.config['multiview'] + self.config['multistep'] + self.config['visual_icl'] + self.config['chat_history'] > 1:
            raise ValueError("Only one of multiview, multistep, visual_icl, chat_history can be enabled at a time.")
        
        if self.config['language_only']:
            if self.config['multiview'] or self.config['multistep']:
                logger.warning("Language only mode should not have multiview or multistep enabled. Setting these arguments to False ...")
                self.config['multiview'] = 0
                self.config['multistep'] = 0


if __name__ == '__main__':
    
    config = {
        'model_name': sys.argv[2],  #'gpt-4o-mini', claude-3-5-sonnet-20241022, sys.argv[2]
        'down_sample_ratio': 1, # 0.000666,
        'model_type': 'remote',
        'language_only': False,
        'dataset': sys.argv[1],
        'chat_history': True, 
        'action_num_per_plan': 5,
        'fov': 100,
        'n_shots' : int(sys.argv[4]),   # int(sys.argv[3])
        'sleep_time':  0, #int(sys.argv[3]),
        'multiview': 0, #sys.argv[3]=='1',
        'boundingbox': 0, #sys.argv[4]=='1',
        'target_only': 0, #sys.argv[5]=='1',
        'multistep':0, #sys.argv[6]=='1',
        'resolution': 500, #int(sys.argv[7]),
        'purpose': "retest", #sys.argv[8],
        'exp_name': sys.argv[3],
        'icl_abl':0, #sys.argv[10]=='1',
        'visual':0 #sys.argv[11]=='1',
    }
    evaluator = EB_NavigationEvaluator(config)
    evaluator.evaluate_main()
