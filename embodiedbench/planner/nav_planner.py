# import torch
import re
import os
import numpy as np
import cv2
import json
from datetime import datetime
# import lmdeploy
# from lmdeploy import pipeline, GenerationConfig, PytorchEngineConfig
from openai import OpenAI
from embodiedbench.planner.planner_config.generation_guide import llm_generation_guide, vlm_generation_guide
from embodiedbench.planner.planner_utils import local_image_to_data_url, truncate_message_prompts
# from embodiedbench.planner.eb_navigation.RemoteModel_claude import RemoteModel
from embodiedbench.planner.remote_model import RemoteModel
from embodiedbench.planner.custom_model import CustomModel
from embodiedbench.evaluator.config.visual_icl_examples.eb_navigation.ebnav_visual_icl import create_example_json_list
from embodiedbench.planner.planner_utils import (
    template,
    template_lang,
    template_memory,
    template_lang_memory,
)
from embodiedbench.main import logger

template = template
template_lang = template_lang
template_memory = template_memory
template_lang_memory = template_lang_memory

MESSAGE_WINDOW_LEN = 5

class EBNavigationPlanner():
    def __init__(self, model_name = '', model_type = 'remote', actions = [], system_prompt = '', examples = '', n_shot=1, obs_key='head_rgb', chat_history=False, language_only=False, multiview = False, multistep = False, visual_icl = False, tp=1, truncate=False, kwargs={}):
        self.model_name = model_name
        self.model_type = model_type
        self.obs_key = obs_key
        self.system_prompt = system_prompt
        self.n_shot = n_shot
        self.chat_history = chat_history # whether to includ all the chat history for prompting
        self.truncate = truncate # whether to truncate message history when chat_history is True
        self.set_actions(actions)
        self.planner_steps = 0
        self.output_json_error = 0
        self.memory_prompt = ""
        self.memory_image_path = None

        self.kwargs = kwargs
        self.action_key = kwargs.pop('action_key', 'action_id')

        self.multiview = multiview
        self.multistep = multistep
        self.visual_icl = visual_icl

        if not self.visual_icl:
            self.examples = examples[:n_shot]
            self.language_only = language_only
        else:
            self.examples = []
            self.language_only = False
            if language_only:
                self.icl_text_only = True
            else:
                self.icl_text_only = False


        if model_type == 'custom':
            self.model = CustomModel(model_name, language_only)
        else:
            self.model = RemoteModel(model_name, model_type, language_only, tp=tp)

    
    def set_actions(self, actions):
        self.actions = actions
        self.available_action_str = self.get_availabel_action_prompt(actions)

    def get_availabel_action_prompt(self, available_actions):
        available_action_str = ''
        for i in range(len(available_actions)):
            available_action_str += '\naction id ' + str(i) + ': ' + str(available_actions[i]) 
            if i < len(available_actions) - 1:
                available_action_str += ', '
        return available_action_str

    def set_memory_context(self, memory_prompt, memory_image_path=None):
        self.memory_prompt = memory_prompt or ""
        self.memory_image_path = memory_image_path if self.memory_prompt else None

    def set_memory_prompt(self, memory_prompt):
        self.set_memory_context(memory_prompt, None)

    def _memory_prompt_block(self):
        if not self.memory_prompt:
            return ""
        return "\n\n" + self.memory_prompt + "\n"

    def _output_template(self):
        if self.memory_prompt:
            return template_lang_memory if self.language_only else template_memory
        return template_lang if self.language_only else template

    def _planning_prompt_tail(self, target_action_count):
        return f'''To achieve the task, 1. Reason about the current visual state and your final goal, and 2. Reflect on the effect of previous actions. 3. Summarize how you learn from the Strategy and Examples provided \
\nAim for about {target_action_count} actions in this step. !!!Notice: you cannot assess the situation until the whole plan in this planning step is finished executed, so plan accordingly.\
\nAt last, output the action id(s) (0 ~ {len(self.actions)-1}) from the available actions to execute. 

The input given to you is {'an first person view observation' if not self.multistep else 'latest 3 steps of the first person view observations'} {'and a overhead view of the house where the silver circle represents where you locates (Notice:The part hanging on the outside is your arm, and it is on your right side)' if self.multiview else ''}. Plan accordingly based on the visual observation.

You are supposed to output in JSON.{self._output_template()}'''

    def process_prompt(self, user_instruction, prev_act_feedback=[]):

        user_instruction = user_instruction.rstrip('.')

        if len(prev_act_feedback) == 0:
            if self.n_shot >= 1:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '\n\n'.join([f'## Task Execution Example {i}: \n {x}' for i,x in enumerate(self.examples)])) 
            else:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '')

            prompt += f'\n\n## Now the human instruction is: {user_instruction}.'

            prompt += self._memory_prompt_block()
            prompt += self._planning_prompt_tail("1-2")
     
        elif self.chat_history:

            # This is to support the sliding window feature
            if self.n_shot >= 1:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '\n\n'.join([f'## Task Execution Example  {i}: \n {x}' for i,x in enumerate(self.examples)])) 
            else:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '')

            prompt += f'\n\n## The human instruction is: {user_instruction}.'

            prompt += '\n\n The action history:'
            for i, action_feedback in enumerate(prev_act_feedback):
                prompt += '\n Step {}, action id {}, {}, env feedback: {}'.format(i, action_feedback[0], self.actions[action_feedback[0]], action_feedback[1])

            prompt += self._memory_prompt_block()
            prompt += f"\n\n{self._planning_prompt_tail('5-6')}"

        else:
            if self.n_shot >= 1:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '\n\n'.join([f'## Task Execution Example  {i}: \n {x}' for i,x in enumerate(self.examples)])) 
            else:
                prompt = self.system_prompt.format(len(self.actions)-1, self.available_action_str, '')

            prompt += f'\n\n## Now the human instruction is: {user_instruction}.'

            prompt += '\n\n The action history:'
            for i, action_feedback in enumerate(prev_act_feedback):
                prompt += '\n Step {}, action id {}, {}, env feedback: {}'.format(i, action_feedback[0], self.actions[action_feedback[0]], action_feedback[1])
            
            prompt += self._memory_prompt_block()
            prompt += f"\n\n{self._planning_prompt_tail('5-6')}"

        return prompt
    

    def get_message(self, image, prompt, messages=[]):

        if self.language_only:
            current_message = {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}],
            }
        elif self.multiview:
            data_url1 = local_image_to_data_url(image_path=image[0])
            data_url2 = local_image_to_data_url(image_path=image[1])
            current_message = {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url1,
                        }
                    }, 
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url2,
                        }
                    },
                    {"type": "text", "text": prompt}],
            }
        elif self.multistep:
            content = []
            for img_path in image:
                data_url = local_image_to_data_url(image_path=img_path)
                content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                            }
                        }) 
            content.append({"type": "text", "text": prompt})
            current_message = {
                "role":"user",
                "content":content
            }
        elif self.visual_icl:
            content = []
            content.append({"type": "text", "text": prompt})
            visual_example = create_example_json_list((not self.icl_text_only))
            content.extend(visual_example)
            content.append({"type": "text", "text": "Below is your current step observation, please starting planning to navigate to the target object by learning from the above-mentioned strategy and in-context learning examples. ### Output nothing else but a JSON string following the above mentioned format ###"})
            data_url = local_image_to_data_url(image_path=image)
            content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": data_url,
                        }
                    }) 
            current_message = {
                "role":"user",
                "content":content
            }
        else:
            data_url = local_image_to_data_url(image_path=image)
            if self.memory_image_path:
                content = [
                    {"type": "text", "text": "Current observation image:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url,
                        }
                    },
                ]
                memory_data_url = local_image_to_data_url(
                    image_path=self.memory_image_path
                )
                content.extend([
                    {
                        "type": "text",
                        "text": (
                            "Retrieved AFTER-action memory image: This is what "
                            "the view became after taking the remembered action "
                            "from a visually similar BEFORE state. Do not "
                            "describe it alone; compare it with the current "
                            "observation to infer the action effect:"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": memory_data_url,
                        }
                    },
                ])
                content.append({"type": "text", "text": prompt})
            else:
                content = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url,
                        }
                    },
                    {"type": "text", "text": prompt},
                ]
            current_message = {
                "role": "user",
                "content": content,
            }

        messages = messages + [current_message]

        return messages[-MESSAGE_WINDOW_LEN:]


    def reset(self):
        # at the beginning of the episode
        self.episode_messages = []
        self.episode_act_feedback = []
        self.planner_steps = 0
        self.output_json_error = 0
        self.memory_prompt = ""
        self.memory_image_path = None
        reset_episode_memory = getattr(self.model, "reset_episode_memory", None)
        if callable(reset_episode_memory):
            try:
                reset_episode_memory()
            except Exception as e:
                logger.warning(f"Failed to reset episode memory: {e}")

    def _content_texts(self, messages):
        texts = []
        for entry in messages:
            for content_item in entry.get("content", []):
                if content_item.get("type") == "text":
                    texts.append(content_item.get("text", ""))
        return texts

    def _observation_for_log(self, obs):
        if isinstance(obs, (str, int, float, bool)) or obs is None:
            return obs
        if isinstance(obs, (list, tuple)):
            return [self._observation_for_log(item) for item in obs]
        if isinstance(obs, dict):
            return {key: self._observation_for_log(value) for key, value in obs.items()}
        return repr(obs)

    def _append_raw_output_log(self, obs, user_instruction, prompt, messages, raw_output, action, valid):
        log_path = os.environ.get("EMBODIEDBENCH_RAW_OUTPUT_LOG")
        if not log_path:
            return

        action_for_log = action
        if isinstance(action, np.ndarray):
            action_for_log = action.tolist()
        elif isinstance(action, np.integer):
            action_for_log = int(action)

        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_name": self.model_name,
            "model_type": self.model_type,
            "planner_step": self.planner_steps,
            "n_shot": self.n_shot,
            "chat_history": self.chat_history,
            "language_only": self.language_only,
            "multiview": self.multiview,
            "multistep": self.multistep,
            "visual_icl": self.visual_icl,
            "user_instruction": user_instruction,
            "observation": self._observation_for_log(obs),
            "action_history": self.episode_act_feedback,
            "prompt": prompt,
            "message_texts": self._content_texts(messages),
            "raw_output": raw_output,
            "parsed_valid": valid,
            "parsed_action": action_for_log,
            "output_json_error": self.output_json_error,
        }

        try:
            log_dir = os.path.dirname(log_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write raw model output log to {log_path}: {e}")

    def language_to_action(self, output_text):
        pattern = r'\*\*\d+\*\*'
        match = re.search(pattern, output_text)
        if match:
            action = int(match.group().strip('*'))
        else:
            print('random action')
            action = np.random.randint(len(self.actions))
        return action
    
    def json_to_action(self, output_text, json_key='executable_plan'):
        valid = True
        try:
            json_object = json.loads(output_text)
            action = [x[self.action_key] for x in json_object[json_key]]
            if not len(action):
                print('empty plan, using random action instead')
                action = np.random.randint(len(self.actions))
        except json.JSONDecodeError as e:
            print("Failed to decode JSON:", e)
            print('random action')
            self.output_json_error += 1
            action = np.random.randint(len(self.actions))
            valid = False
        except Exception as e:
            # Catch-all for any other unexpected errors not handled specifically
            print("An unexpected error occurred:", e)
            print('Using random action due to an unexpected error')
            action = np.random.randint(len(self.actions))
            valid = False
        return action, valid

    def _store_episode_memory(self, obs, user_instruction, raw_output, action, valid):
        store_episode_memory = getattr(self.model, "store_episode_memory", None)
        if not callable(store_episode_memory):
            return
        try:
            store_episode_memory(
                observation=obs,
                user_instruction=user_instruction,
                action_history=self.episode_act_feedback,
                raw_output=raw_output,
                parsed_action=action,
                parsed_valid=valid,
                planner_step=self.planner_steps,
            )
        except Exception as e:
            logger.warning(f"Failed to store episode memory: {e}")

        
    def act_custom(self, prompt, obs):
        assert type(obs) == str # input image path
        out = self.model.respond(prompt, obs)
        out = out.replace("'",'"')
        out = out.replace('\"s ', "\'s ")
        out = out.replace('```json', '').replace('```', '')
        logger.debug(f"Model Output:\n{out}\n")
        self.planner_steps += 1
        action, valid = self.json_to_action(out)
        self._append_raw_output_log(
            obs=obs,
            user_instruction="",
            prompt=prompt,
            messages=[{"content": [{"type": "text", "text": prompt}]}],
            raw_output=out,
            action=action,
            valid=valid,
        )
        self._store_episode_memory(obs, "", out, action, valid)
        if valid:
            return action, out
        else:
            out = '''{"visual_state_description":"invalid json, random action", "reasoning_and_reflection":"invalid json, random action",
                   "language_plan":"invalid json, random action"}'''
            return action, out


    def act(self, observation, user_instruction):
        if type(observation) == dict:
            obs = observation[self.obs_key]
        else:
            obs = observation # input image path
        
        prompt = self.process_prompt(user_instruction, prev_act_feedback=self.episode_act_feedback)
        if self.model_type == 'custom':
            return self.act_custom(prompt, obs)

        if len(self.episode_messages) == 0:
             self.episode_messages = self.get_message(obs, prompt)
        else:
            if self.chat_history:
                self.episode_messages = self.get_message(obs, prompt, self.episode_messages)
            else:
                self.episode_messages = self.get_message(obs, prompt)
        
        # Apply truncation if chat_history and truncate are both True
        messages_to_send = self.episode_messages
        if self.chat_history and self.truncate:
            messages_to_send = truncate_message_prompts(self.episode_messages)
        
        for entry in messages_to_send:
            for content_item in entry["content"]:
                if content_item["type"] == "text":
                    text_content = content_item["text"]
                    logger.debug(f"Model Input:\n{text_content}\n")

        try:
            out = self.model.respond(messages_to_send)
        except Exception as e:
            print(e)
            if (
                'qwen' in self.model_name.lower()
                and os.environ.get("EMBODIEDBENCH_RANDOM_ON_QWEN_ERROR", "0") == "1"
            ):
                return -2,'''{"visual_state_description":"qwen model generate empty action due to inappropriate content check", "reasoning_and_reflection":"invalid json, random action",
                   "language_plan":"invalid json, random action"}'''
            raise

        if self.chat_history:
            self.episode_messages.append(
                {
                "role": "assistant",
                "content": [{"type": "text", "text": out}],
                }
            )
            
        logger.debug(f"Model Output:\n{out}\n")
        action, valid = self.json_to_action(out)
        self._append_raw_output_log(
            obs=obs,
            user_instruction=user_instruction,
            prompt=prompt,
            messages=messages_to_send,
            raw_output=out,
            action=action,
            valid=valid,
        )
        self._store_episode_memory(obs, user_instruction, out, action, valid)
        self.planner_steps += 1
        if valid:
            return action, out
        else:
            out = '''{"visual_state_description":"invalid json, random action", "reasoning_and_reflection":"invalid json, random action",
                   "language_plan":"invalid json, random action"}'''
            return action, out

    def update_info(self, info):
        """Update episode feedback history."""
        self.episode_act_feedback.append([
            info['action_id'],
            info['env_feedback']
        ])


        
