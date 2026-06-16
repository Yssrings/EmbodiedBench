import json
import sys
import os
import base64
import httpx
from openai import OpenAI
import typing_extensions as typing
from embodiedbench.planner.planner_config.generation_guide import (
    llm_generation_guide,
    llm_generation_guide_memory,
    vlm_generation_guide,
    vlm_generation_guide_memory,
)
from embodiedbench.planner.planner_config.generation_guide_manip import llm_generation_guide_manip, vlm_generation_guide_manip
from embodiedbench.planner.planner_utils import convert_format_2claude, convert_format_2gemini, ActionPlan_1, ActionPlan, ActionPlan_lang, \
                                             ActionPlan_1_memory, ActionPlanMemory, ActionPlanLangMemory, \
                                             ActionPlan_1_manip, ActionPlan_manip, ActionPlan_lang_manip, fix_json

temperature = 0
max_completion_tokens = int(os.environ.get("EMBODIEDBENCH_MAX_COMPLETION_TOKENS", "512"))
openai_timeout = float(os.environ.get("OPENAI_TIMEOUT", "120"))
openai_max_retries = int(os.environ.get("OPENAI_MAX_RETRIES", "0"))
response_format_mode = os.environ.get("EMBODIEDBENCH_RESPONSE_FORMAT", "json_schema").lower()
remote_url = (
    os.environ.get('remote_url')
    or os.environ.get('OPENAI_BASE_URL')
    or os.environ.get('VLLM_BASE_URL')
    or "http://127.0.0.1:8000/v1"
)
remote_api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")

def make_local_openai_client():
    kwargs = {
        "api_key": remote_api_key,
        "base_url": remote_url,
        "timeout": openai_timeout,
        "max_retries": openai_max_retries,
    }
    if os.environ.get("EMBODIEDBENCH_TRUST_PROXY_ENV", "0").lower() not in ("1", "true", "yes", "on"):
        kwargs["http_client"] = httpx.Client(trust_env=False, timeout=openai_timeout)
    return OpenAI(**kwargs)

class RemoteModel:
    def __init__(
        self,
        model_name,
        model_type='remote',
        language_only=False,
        tp=1,
        task_type=None # used to distinguish between manipulation and other environments
    ):
        self.model_name = model_name
        self.model_type = model_type
        self.language_only = language_only
        self.task_type = task_type

        if self.model_type == 'local':
            from lmdeploy import pipeline, GenerationConfig, PytorchEngineConfig
            backend_config = PytorchEngineConfig(session_len=12000, dtype='float16', tp=tp)
            self.model = pipeline(self.model_name, backend_config=backend_config)
        else:
            if "claude" in self.model_name:
                import anthropic
                self.model = anthropic.Anthropic(
                    api_key=os.environ.get("ANTHROPIC_API_KEY"),
                )
            elif "gemini" in self.model_name:
                self.model = OpenAI(
                    api_key=os.environ.get("GEMINI_API_KEY"),
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
                )
            elif "gpt" in self.model_name:
                self.model = OpenAI()
            elif 'qwen' in self.model_name:
                self.model = OpenAI(
                    api_key=os.getenv("DASHSCOPE_API_KEY"),
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
            elif "Qwen3-VL" in self.model_name:
                self.model = make_local_openai_client()
            elif "Qwen2-VL" in self.model_name:
                self.model = make_local_openai_client()
            elif "Qwen2.5-VL" in self.model_name:
                self.model = make_local_openai_client()
            elif "Llama-3.2-11B-Vision-Instruct" in self.model_name:
                self.model = make_local_openai_client()
            elif "OpenGVLab/InternVL" in self.model_name:
                self.model = make_local_openai_client()
            elif "meta-llama/Llama-3.2-90B-Vision-Instruct" in self.model_name:
                self.model = make_local_openai_client()
            elif "90b-vision-instruct" in self.model_name: # you can use fireworks to inference
                self.model = OpenAI(base_url='https://api.fireworks.ai/inference/v1',
                                    api_key=os.environ.get("firework_API_KEY"))
            else:
                try:
                    self.model = make_local_openai_client()
                except:
                    raise ValueError(f"Unsupported model name: {model_name}")


    def respond(self, message_history: list):
        if self.model_type == 'local':
            return self._call_local(message_history)
        else:
            if "claude" in self.model_name:
                return self._call_claude(message_history)
            elif "gemini" in self.model_name:
                return self._call_gemini(message_history)
            elif "gpt" in self.model_name:
                return self._call_gpt(message_history)
            elif 'qwen' in self.model_name:
                return self._call_gpt(message_history)
            elif "Qwen3-VL" in self.model_name:
                return self._call_qwen7b(message_history)
            elif "Qwen2-VL-7B-Instruct" in self.model_name:
                return self._call_qwen7b(message_history)
            elif "Qwen2.5-VL-7B-Instruct" in self.model_name:
                return self._call_qwen7b(message_history)
            elif "Qwen2-VL-72B-Instruct" in self.model_name:
                return self._call_qwen72b(message_history)
            elif "Qwen2.5-VL-72B-Instruct" in self.model_name:
                return self._call_qwen72b(message_history)
            elif "Llama-3.2-11B-Vision-Instruct" in self.model_name:
                return self._call_llama11b(message_history)
            elif "meta-llama/Llama-3.2-90B-Vision-Instruct" in self.model_name:
                return self._call_qwen72b(message_history)
            elif "90b-vision-instruct" in self.model_name:
                return self._call_llama90(message_history)
            elif "OpenGVLab/InternVL" in self.model_name:
                return self._call_intern38b(message_history)
            # elif "OpenGVLab/InternVL2_5-38B" in self.model_name:
            #     return self._call_intern38b(message_history)
            # elif "OpenGVLab/InternVL2_5-78B" in self.model_name:
            #     return self._call_intern38b(message_history)
            else:
                raise ValueError(f"Unsupported model name: {self.model_name}")

    def respond_json(
        self,
        message_history: list,
        json_schema=None,
        schema_name="embodied_json",
    ):
        """Call the model for a non-planner JSON response."""
        if json_schema is None:
            response_format = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": json_schema,
                },
            }

        if self.model_type == "local":
            from lmdeploy import GenerationConfig

            response = self.model(
                message_history,
                gen_config=GenerationConfig(
                    temperature=temperature,
                    response_format=response_format,
                    max_new_tokens=max_completion_tokens,
                ),
            )
            return fix_json(response.text)

        if "claude" in self.model_name:
            return self._call_claude(message_history)

        messages = self._json_message_history(message_history)
        model_name = self.model_name
        if "90b-vision-instruct" in self.model_name:
            model_name = "accounts/fireworks/models/llama-v3p2-90b-vision-instruct"

        response = self.model.chat.completions.create(
            model=model_name,
            messages=messages,
            **self._response_format_kwargs(response_format),
            **self._temperature_kwargs(),
            **self._completion_token_kwargs(),
        )
        return fix_json(response.choices[0].message.content)

    def _json_message_history(self, message_history: list):
        if self.language_only:
            return message_history
        needs_gemini_image_format = (
            "gemini" in self.model_name
            or "Qwen3-VL" in self.model_name
            or "Qwen2-VL" in self.model_name
            or "Qwen2.5-VL" in self.model_name
            or "Llama-3.2-11B-Vision-Instruct" in self.model_name
            or "meta-llama/Llama-3.2-90B-Vision-Instruct" in self.model_name
        )
        if needs_gemini_image_format:
            return convert_format_2gemini(message_history)
        return message_history

    def _completion_token_kwargs(self):
        if self.model_name.startswith("gpt-5"):
            return dict(max_completion_tokens=max_completion_tokens)
        return dict(max_tokens=max_completion_tokens)

    def _temperature_kwargs(self):
        if self.model_name.startswith("gpt-5"):
            return {}
        return dict(temperature=temperature)

    def _response_format_kwargs(self, response_format):
        if response_format_mode in ("", "none", "off", "disabled"):
            return {}
        if response_format_mode == "json_object":
            return {"response_format": {"type": "json_object"}}
        return {"response_format": response_format}

    def _has_retrieved_memory(self, message_history: list) -> bool:
        markers = (
            "Retrieved visual memory for reference:",
            "Retrieved memories for reference:",
            "Retrieved past experiences from visually similar observations:",
            "Relevant past experiences:",
            "memory_visual_state_description",
            "effect_of_the_remembered_action",
            "lesson_learned_from_memory",
        )
        for message in message_history:
            for item in message.get("content", []):
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if any(marker in text for marker in markers):
                        return True
        return False

    def _planning_schema(self, message_history: list):
        if self.task_type == 'manip':
            return llm_generation_guide_manip if self.language_only else vlm_generation_guide_manip
        if self._has_retrieved_memory(message_history):
            return llm_generation_guide_memory if self.language_only else vlm_generation_guide_memory
        return llm_generation_guide if self.language_only else vlm_generation_guide

    def _planning_response_format(self, message_history: list):
        return dict(
            type='json_schema',
            json_schema=dict(
                name='embodied_planning',
                schema=self._planning_schema(message_history),
            ),
        )

    def _call_local(self, message_history: list):
        response_format = self._planning_response_format(message_history)
        response = self.model(
            message_history,
            gen_config=GenerationConfig(
                temperature=temperature,
                response_format=response_format,
                max_new_tokens=max_completion_tokens,
            )
        )
        out = response.text
        out = fix_json(out)
        return out

    def _call_claude(self, message_history: list):

        if not self.language_only:
            message_history = convert_format_2claude(message_history)

        response = self.model.messages.create(
            model=self.model_name,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            messages=message_history
        )

        return response.content[0].text 

    def _call_gemini(self, message_history: list):

        if not self.language_only:
            message_history = convert_format_2gemini(message_history)

        if self.task_type == 'manip':
            response = self.model.beta.chat.completions.parse(
                model=self.model_name, 
                messages=message_history,
                response_format= ActionPlan_lang_manip if self.language_only else ActionPlan_manip,
                temperature=temperature,
                max_tokens=max_completion_tokens
            )
        else:
            response = self.model.beta.chat.completions.parse(
                model=self.model_name, 
                messages=message_history,
                response_format=(
                    (ActionPlanLangMemory if self.language_only else ActionPlanMemory)
                    if self._has_retrieved_memory(message_history)
                    else (ActionPlan_lang if self.language_only else ActionPlan)
                ),
                temperature=temperature,
                max_tokens=max_completion_tokens
            )
        tokens = response.usage.prompt_tokens

        return str(response.choices[0].message.parsed.model_dump_json())

    def _call_gpt(self, message_history: list):

        response_format = self._planning_response_format(message_history)

        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=message_history,
            response_format=response_format,
            **self._temperature_kwargs(),
            **self._completion_token_kwargs()
        )
        out = response.choices[0].message.content
        return out
    
    def _call_qwen7b(self, message_history: list):

        if not self.language_only:
            message_history = convert_format_2gemini(message_history)

        response_format = self._planning_response_format(message_history)

        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=message_history,
            **self._response_format_kwargs(response_format),
            temperature=temperature,
            max_tokens=max_completion_tokens
        )

        out = response.choices[0].message.content
        return out
    
    def _call_llama90(self, message_history: list):
        if self.task_type == "manip":
            response = self.model.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p2-90b-vision-instruct",
                messages=message_history,
                response_format={"type": "json_object", "schema": ActionPlan_1_manip.model_json_schema()},
                temperature = temperature
            )
            out = response.choices[0].message.content
            
        else:
            response = self.model.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p2-90b-vision-instruct",
                messages=message_history,
                response_format={
                    "type": "json_object",
                    "schema": (
                        ActionPlan_1_memory
                        if self._has_retrieved_memory(message_history)
                        else ActionPlan_1
                    ).model_json_schema(),
                },
                temperature = temperature
            )
            out = response.choices[0].message.content
        return out
    
    def _call_llama11b(self, message_history):

        if not self.language_only:
            message_history = convert_format_2gemini(message_history)

        response_format = self._planning_response_format(message_history)

        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=message_history,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_completion_tokens
        )
        out = response.choices[0].message.content
        return out
    

    def _call_qwen72b(self, message_history):
        if not self.language_only:
            message_history = convert_format_2gemini(message_history)

        response_format = self._planning_response_format(message_history)
        
        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=message_history,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_completion_tokens
        )

        # easy to meet json errors
        out = response.choices[0].message.content
        out = fix_json(out)
        return out
    
    def _call_intern38b(self, message_history):

        # if not self.language_only:
        #     message_history = convert_format_2gemini(message_history)

        # no use, lmdeploy use support json schema only if it is pytorch-backended
        response_format = self._planning_response_format(message_history)

        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=message_history,
            # response_format=response_format,
            temperature=temperature,
            max_tokens=max_completion_tokens,
        )

        # easy to meet json errors
        out = response.choices[0].message.content
        out = fix_json(out)
        return out



if __name__ == "__main__":

    model = RemoteModel(
        'Qwen/Qwen2-VL-72B-Instruct', #'meta-llama/Llama-3.2-11B-Vision-Instruct',
        True #False
    )#'claude-3-5-sonnet-20241022, Qwen/Qwen2-VL-72B-Instruct, meta-llama/Llama-3.2-11B-Vision-Instruct


    def encode_image(image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
        

    base64_image = encode_image("../../evaluator/midlevel/output.png")
        
    messages=[
        {
            "role": "user",
            "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_image}",
                }
            },
            {
                "type": "text",
                "text":f"What do you think for this picture?? {template}?"
            },
            ],
        }
    ]

    response = model.respond(messages)
    print(response)
