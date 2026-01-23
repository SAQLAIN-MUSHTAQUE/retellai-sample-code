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
from .prompts import system_prompt, begin_sentence, analyzed_call_prompt, onboarding_prompt_template, onboarding_check_prompt_template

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

    def normalize_user_content(self, content: str) -> str:
        """Normalize user content to prevent false positive jailbreak detection"""
        if not content:
            return content
        
        words = content.split()
        normalized_words = []
        i = 0
        
        while i < len(words):
            word = words[i]
            if len(word) == 1 and word.isalpha():
                # Check if this is part of a spelling pattern (multiple single letters)
                spelling_sequence = [word]
                j = i + 1
                while j < len(words) and len(words[j]) == 1 and words[j].isalpha():
                    spelling_sequence.append(words[j])
                    j += 1
                
                if len(spelling_sequence) >= 3:
                    # It's a spelling pattern, combine them
                    combined = "".join(spelling_sequence).lower()
                    normalized_words.append(f"(spelling: {combined})")
                    i = j
                else:
                    normalized_words.append(word)
                    i += 1
            else:
                normalized_words.append(word)
                i += 1
        
        return " ".join(normalized_words)

    async def draft_begin_message(self, is_onboarding=False, user_startup_data=None, founder_name=None):
        if is_onboarding:
            # Generate the onboarding content using the onboarding prompt template
            user_data_str = json.dumps(user_startup_data) if user_startup_data else "{}"
            onboarding_prompt = onboarding_prompt_template.format(
                founder_name=founder_name or "",
                user_startup_data=user_data_str
            )
            system_content = json.loads(json.dumps(onboarding_prompt))
            prompt = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": "Start the onboarding conversation."}    
            ]
            
            # Generate the onboarding content - natural text response, not JSON
            response_obj = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=prompt,
                temperature=0,
                max_tokens=2000,
            )
            
            content = response_obj.choices[0].message.content
        else:
            content = begin_sentence

        response = ResponseResponse(
            response_id=0,
            content=content,
            content_complete=True,
            end_call=False,
        )
        return response

    def convert_transcript_to_messages(self, transcript: List[Utterance]):
        messages = []
        for utterance in transcript:
            if utterance.role == "agent":
                content = json.loads(json.dumps(utterance.content or ""))
                messages.append({"role": "assistant", "content": content})
            else:
                if utterance.content and utterance.content.strip():
                    normalized_content = self.normalize_user_content(utterance.content)
                    content = json.loads(json.dumps(normalized_content))
                    if messages and messages[-1]["role"] == "user":
                        messages[-1]["content"] += " " + content
                    else:
                        messages.append({"role": "user", "content": content})
                else:
                    if messages and messages[-1]["role"] == "user":
                        messages[-1]["content"] += " ..."
                    else:
                        messages.append({"role": "user", "content": "..."})
        return messages

    def prepare_onboarding_prompt(self, founder_name: str, user_startup_data: dict, transcript: List[Utterance], func_result=None):
        user_data_str = json.dumps(user_startup_data)
        onboarding_prompt = onboarding_prompt_template.format(
            founder_name=founder_name,
            user_startup_data=user_data_str
        )
        system_content = json.loads(json.dumps(onboarding_prompt))
        prompt = [{"role": "system", "content": system_content}]
        
        transcript_messages = self.convert_transcript_to_messages(transcript)
        for message in transcript_messages:
            prompt.append(message)
        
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
            tool_content = json.loads(json.dumps(func_result["result"] or ''))
            prompt.append({
                "role": "tool",
                "content": tool_content,
                "tool_call_id": func_result["id"]
            })
        
        return prompt

    def prepare_prompt(self, request: ResponseRequiredRequest, func_result=None, is_onboarding=False, founder_name=None, user_startup_data=None):
        if is_onboarding:
            return self.prepare_onboarding_prompt(founder_name, user_startup_data, request.transcript, func_result)
        
        system_content_str = json.dumps(system_prompt)
        system_content = json.loads(system_content_str)
        prompt = [{"role": "system", "content": system_content}]
        transcript_messages = self.convert_transcript_to_messages(request.transcript)

        for message in transcript_messages:
            prompt.append(message)

        if request.interaction_type == "reminder_required":
            reminder_content_str = json.dumps("(Now the user has not responded in a while, you would say:)")
            reminder_content = json.loads(reminder_content_str)
            prompt.append(
                {
                    "role": "user",
                    "content": reminder_content,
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

            tool_content_str = json.dumps(func_result["result"] or '')
            tool_content = json.loads(tool_content_str)
            prompt.append({
                "role": "tool",
                "content": tool_content,
                "tool_call_id": func_result["id"]
            })

        return prompt

    async def analyze_call_intent(self, transcript: List[Utterance], is_onboarding=False, founder_name=None) -> dict:
        """
        Analyze if user wants to end the call or if onboarding is complete.
        NOTE: This is stateless - we extract conversation pairs from the transcript
        that's passed in. No global storage - each call is isolated by call_id.
        """
        if not transcript:
            return {"should_end_call": False, "confidence": 0.0}
        
        # Extract conversation pairs from transcript (stateless - no storage)
        conversation_pairs = []
        current_user = None
        
        for utterance in transcript:
            if utterance.role == "user":
                normalized = self.normalize_user_content(utterance.content or "")
                current_user = json.loads(json.dumps(normalized))
            elif utterance.role == "agent" and current_user is not None:
                assistant_content = json.loads(json.dumps(utterance.content or ""))
                conversation_pairs.append({
                    "user": current_user,
                    "assistant": assistant_content
                })
                current_user = None
        
        if current_user is not None:
            conversation_pairs.append({
                "user": current_user,
                "assistant": ""
            })
        
        if not conversation_pairs:
            return {"should_end_call": False, "confidence": 0.0}
        
        # Get last 2-3 pairs for context (from transcript, not stored)
        last_pairs = conversation_pairs[-3:] if len(conversation_pairs) >= 3 else conversation_pairs
        
        conversation_text = ""
        for i, pair in enumerate(last_pairs, 1):
            user_msg = pair.get("user", "")
            assistant_msg = pair.get("assistant", "")
            conversation_text += f"Turn {i}:\n"
            conversation_text += f"User: {user_msg}\n"
            if assistant_msg:
                conversation_text += f"Assistant: {assistant_msg}\n"
            conversation_text += "\n"
        
        if is_onboarding:
            founder_name_str = founder_name or "there"
            conversation_history_encoded = json.loads(json.dumps(conversation_text))
            onboarding_check_prompt = onboarding_check_prompt_template.format(
                conversation_history=conversation_history_encoded,
                founder_name=founder_name_str
            )
            
            try:
                response = await self.client.chat.completions.create(
                    model=self.deployment_name,
                    messages=[{"role": "user", "content": onboarding_check_prompt}],
                    temperature=0,
                    max_tokens=300,
                    response_format={"type": "json_object"}
                )
                
                result = json.loads(response.choices[0].message.content)
                return result
            except Exception as e:
                print(f"Error analyzing onboarding intent: {e}")
                return {"should_end_call": False, "confidence": 0.0, "reason": "analysis_error"}
        else:
            conversation_history_encoded = json.loads(json.dumps(conversation_text))
            analysis_prompt = analyzed_call_prompt.format(conversation_history=conversation_history_encoded)
            
            try:
                response = await self.client.chat.completions.create(
                    model=self.deployment_name,
                    messages=[{"role": "user", "content": analysis_prompt}],
                    temperature=0,
                    max_tokens=150,
                    response_format={"type": "json_object"}
                )
                
                result = json.loads(response.choices[0].message.content)
                return result
            except Exception as e:
                print(f"Error analyzing call intent: {e}")
                return {"should_end_call": False, "confidence": 0.0, "reason": "analysis_error"}

    def prepare_functions(self, is_onboarding=False):
        functions = [
            {
                "type": "function",
                "function": {
                    "name": "end_call",
                    "description": "End the call when user explicitly requests it or shows clear intent to end the conversation (goodbye, bye, thanks that's all, gotta go, call you back, talk later, etc.).",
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
        ]
        
        if is_onboarding:
            functions.append({
                "type": "function",
                "function": {
                    "name": "complete_onboarding",
                    "description": "Call this when onboarding is complete. Extract the answers to both questions and provide the wrap-up message.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "response": {
                                "type": "string",
                                "description": "The wrap-up message to say to the user, including the recap and the closing statement about showing how to reach out to investors."
                            },
                            "pain_point": {
                                "type": "string",
                                "description": "The answer to question 1: What's keeping you up at night right now as a founder?"
                            },
                            "next_goal": {
                                "type": "string",
                                "description": "The answer to question 2: What's one win you'd love to unlock in the next 30 days?"
                            }
                        },
                        "required": ["response", "pain_point", "next_goal"]
                    }
                }
            })
        
        return functions

    async def draft_response(self, request, func_result=None, is_onboarding=False, founder_name=None, user_startup_data=None):
        if not func_result:
            intent = await self.analyze_call_intent(request.transcript, is_onboarding=is_onboarding, founder_name=founder_name)
            if intent.get("should_end_call", False) and intent.get("confidence", 0.0) > 0.9:
                print(f"🤖 Intent Analysis: {'Onboarding complete' if is_onboarding else 'User wants to end call'} (confidence: {intent.get('confidence', 0.0):.2f}, reason: {intent.get('reason', 'N/A')})")
                wrap_up_message = intent.get("wrap_up_message", "")
                if is_onboarding and wrap_up_message:
                    content = wrap_up_message
                else:
                    content = "Thank you for calling! Have a great day. Goodbye!"
                response = ResponseResponse(
                    response_id=request.response_id,
                    content=content,
                    content_complete=True,
                    end_call=True,
                )
                print(f"🤖 AI Response: {response.content}")
                yield response
                return
        
        prompt = self.prepare_prompt(request, func_result, is_onboarding, founder_name, user_startup_data)
        print(f"request.response_id: {request.response_id}")
        print(f"Prompt messages count: {len(prompt)}")

        last_func_name = None
        last_func_args = None
        accumulated_content = ""
        tool_calls = {}

        try:
            stream = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=prompt,
                    tools=self.prepare_functions(is_onboarding=is_onboarding),
                tool_choice="auto",
                stream=True,
                temperature=0.0,
                max_tokens=2000,
            )
        except Exception as e:
            print(f"Error creating chat completion: {e}")
            error_response = ResponseResponse(
                response_id=request.response_id,
                content="I apologize, but I'm having trouble processing that. Could you please rephrase?",
                content_complete=True,
                end_call=False,
            )
            print(f"🤖 AI Response: {error_response.content}")
            yield error_response
            return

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
                    end_message = func_args.get("message", "")
                    print(f"🤖 AI Response: {end_message}")

                    response = ResponseResponse(
                        response_id=request.response_id,
                        content=end_message,
                        content_complete=True,
                        end_call=True,
                    )
                    yield response

                elif func_name == "complete_onboarding":
                    print(f"Calling complete_onboarding function")
                    print(f"Function arguments: {func_args}")
                    wrap_up_message = func_args.get("response", "")
                    pain_point = func_args.get("pain_point", "")
                    next_goal = func_args.get("next_goal", "")
                    
                    print(f"🤖 Onboarding Complete!")
                    print(f"Pain Point: {pain_point}")
                    print(f"Next Goal: {next_goal}")
                    print(f"🤖 AI Response: {wrap_up_message}")

                    response = ResponseResponse(
                        response_id=request.response_id,
                        content=wrap_up_message,
                        content_complete=True,
                        end_call=True,
                    )
                    yield response

                elif func_name == "record_appointment":
                    print(f"Calling record_appointment function")
                    print(f"Function arguments: {func_args}")
                    appointment_message = func_args.get("message", "")
                    print(f"🤖 AI Response: {appointment_message}")

                    try:
                        response = ResponseResponse(
                            response_id=request.response_id,
                            content=appointment_message,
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

                    async for response in self.draft_response(request, func_result, is_onboarding, founder_name, user_startup_data):
                        yield response

        elif finish_reason in ["stop", "length"]:
            if accumulated_content:
                print(f"🤖 AI Response: {accumulated_content}")
            response = ResponseResponse(
                response_id=request.response_id,
                content="",
                content_complete=True,
                end_call=False,
            )
            yield response
