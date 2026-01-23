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

load_dotenv(override=True)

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
        print(f"LlmClient initialized with deployment: {self.deployment_name}")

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

    def prepare_prompt(self, request: ResponseRequiredRequest):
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
        return prompt

    async def draft_response(self, request: ResponseRequiredRequest):
        prompt = self.prepare_prompt(request)
        print(f"Sending to Azure OpenAI (deployment: {self.deployment_name}):")
        # print(json.dumps(prompt, indent=2, ensure_ascii=False))
        stream = await self.client.chat.completions.create(
            model=self.deployment_name,
            messages=prompt,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                response = ResponseResponse(
                    response_id=request.response_id,
                    content=chunk.choices[0].delta.content,
                    content_complete=False,
                    end_call=False,
                )
                yield response

        response = ResponseResponse(
            response_id=request.response_id,
            content="",
            content_complete=True,
            end_call=False,
        )
        yield response
