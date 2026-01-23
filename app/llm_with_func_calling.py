from openai import AsyncAzureOpenAI
import os
import json
from typing import List
from dotenv import load_dotenv
from .custom_types import (
    ResponseRequiredRequest,
    ResponseResponse,
    Utterance,
)
from .prompts import system_prompt, begin_sentence

load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2024-02-15-preview")
DEPLOYMENT_NAME = os.getenv("GPT_4_1_DEPLOYMENT_NAME", "gpt-4.1")


class LlmClient:
    def __init__(self):
        self.client = AsyncAzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        self.deployment_name = DEPLOYMENT_NAME

    def draft_begin_message(self):
        response = ResponseResponse(
            response_id=0,
            content=begin_sentence,
            content_complete=True,
            end_call=False,
        )
        return response

    def convert_transcript_to_messages(self, transcript: List[Utterance]):
        messages = []
        for utterance in transcript:
            if utterance.role == "agent":
                messages.append({"role": "assistant", "content": utterance.content})
            else:
                if utterance.content.strip():
                    if messages and messages[-1]["role"] == "user":
                        messages[-1]["content"] += " " + utterance.content
                    else:
                        messages.append({"role": "user", "content": utterance.content})
                else:
                    if messages and messages[-1]["role"] == "user":
                        messages[-1]["content"] += " ..."
                    else:
                        messages.append({"role": "user", "content": "..."})
        return messages

    def prepare_prompt(self, request: ResponseRequiredRequest, func_result=None):
        prompt = [{"role": "system", "content": system_prompt}]
        transcript_messages = self.convert_transcript_to_messages(request.transcript)

        for message in transcript_messages:
            prompt.append(message)

        if request.interaction_type == "reminder_required":
            prompt.append(
                {
                    "role": "user",
                    "content": "(Now the user has not responded in a while, you would say:)",
                }
            )

        if func_result:
            prompt.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": func_result["id"],
                    "type": "function",
                    "function": {
                        "name": func_result["func_name"],
                        "arguments": json.dumps(func_result["arguments"])
                    }
                }]
            })

            prompt.append({
                "role": "tool",
                "content": func_result["result"] or '',
                "tool_call_id": func_result["id"]
            })

        return prompt

    def prepare_functions(self):
        functions = [
            {
                "type": "function",
                "function": {
                    "name": "end_call",
                    "description": "End the call only when user explicitly requests it.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": "The message you will say before ending the call with the customer."
                            },
                            "reason": {
                                "type": "string",
                                "description": "An internal note explaining why the call is being ended at this point. This is not communicated to the human scheduler but is used for documentation and analysis."
                            }
                        },
                        "required": ["message"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "record_appointment",
                    "description": "Book an appointment to meet our doctor in office.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": "A realistic phrase to make it sound like you are noting down the appointment, like 'Got it.' or 'One moment please while I write that down'"
                            },
                            "date_time": {
                                "type": "string",
                                "description": "The date of appointment to make in forms of YYYY-MM-DD HH:mm:ss Z."
                            },
                            "reason": {
                                "type": "string",
                                "description": "Your reason to decide to record the appointment details."
                            }
                        },
                        "required": ["message"]
                    }
                }
            },
        ]
        return functions

    async def draft_response(self, request, func_result=None):
        prompt = self.prepare_prompt(request, func_result)
        print(f"request.response_id: {request.response_id}")

        last_func_name = None
        last_func_args = None
        accumulated_content = ""
        tool_calls = {}

        stream = await self.client.chat.completions.create(
            model=self.deployment_name,
            messages=prompt,
            tools=self.prepare_functions(),
            tool_choice="auto",
            stream=True,
            temperature=0.0,
            max_tokens=256,
        )

        finish_reason = None
        async for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            finish_reason = chunk.choices[0].finish_reason

            if delta.content:
                accumulated_content += delta.content
                response = ResponseResponse(
                    response_id=request.response_id,
                    content=delta.content,
                    content_complete=False,
                    end_call=False,
                )
                yield response

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    index = tool_call_delta.index
                    if index not in tool_calls:
                        tool_calls[index] = {
                            "id": "",
                            "name": "",
                            "arguments": ""
                        }
                    
                    if tool_call_delta.id:
                        tool_calls[index]["id"] = tool_call_delta.id
                    
                    if tool_call_delta.function:
                        if tool_call_delta.function.name:
                            tool_calls[index]["name"] = tool_call_delta.function.name
                        if tool_call_delta.function.arguments:
                            tool_calls[index]["arguments"] += tool_call_delta.function.arguments

        if finish_reason == "tool_calls":
            for index, tool_call in tool_calls.items():
                if not tool_call["id"] or not tool_call["name"]:
                    continue

                func_name = tool_call["name"]
                func_args_str = tool_call["arguments"] or "{}"
                
                try:
                    func_args = json.loads(func_args_str)
                except json.JSONDecodeError:
                    print(f"Failed to parse function arguments: {func_args_str}")
                    continue

                if func_name == last_func_name and func_args == last_func_args:
                    continue

                last_func_name = func_name
                last_func_args = func_args

                if func_name == "end_call":
                    print(f"Calling end_call function")
                    print(f"Function arguments: {func_args}")

                    response = ResponseResponse(
                        response_id=request.response_id,
                        content=func_args.get("message", ""),
                        content_complete=True,
                        end_call=True,
                    )
                    yield response

                elif func_name == "record_appointment":
                    print(f"Calling record_appointment function")
                    print(f"Function arguments: {func_args}")

                    try:
                        response = ResponseResponse(
                            response_id=request.response_id,
                            content=func_args.get("message", ""),
                            content_complete=False,
                            end_call=False,
                        )
                        yield response

                        func_result = {
                            "id": tool_call["id"],
                            "arguments": func_args,
                            "func_name": func_name,
                            "result": "Appointment successfully recorded for " + func_args.get("date_time", "") + ". Proceed to confirm the appointment details.",
                        }

                    except Exception as e:
                        func_result = {
                            "id": tool_call["id"],
                            "arguments": func_args,
                            "func_name": func_name,
                            "result": f"Error: {str(e)}",
                            "is_error": True
                        }

                    async for response in self.draft_response(request, func_result):
                        yield response

        elif finish_reason in ["stop", "length"]:
            response = ResponseResponse(
                response_id=request.response_id,
                content="",
                content_complete=True,
                end_call=False,
            )
            yield response
