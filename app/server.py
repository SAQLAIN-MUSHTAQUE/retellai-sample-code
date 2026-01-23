import json
import os
import asyncio
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from concurrent.futures import TimeoutError as ConnectionTimeoutError
from retell import Retell
from .custom_types import (
    ConfigResponse,
    ResponseRequiredRequest,
)
from .llm_with_func_calling import LlmClient

load_dotenv(override=True)
app = FastAPI()
retell = Retell(api_key=os.environ["RETELL_API_KEY"])

# Sample user startup data for onboarding
USER_STARTUP_DATA = {
    'user_full_name': 'Saqlain Mushtaque',
    'user_bio': 'Saqlain Mushtaque (Co-Founder & CIO): Cloud and infrastructure specialist with prior experience as an immigration consultant; focuses on secure, scalable cloud and AI-integrated solutions (AWS, Azure) to ensure platform reliability and data security. Muddassir Aqeel (Founder & CEO): Entrepreneur and solutions architect; co-launched and scaled multiple startups including AI consultancy Ragioneer; expertise in Generative AI, RAG systems, and recommendation engines. Aqib Tariq (Co-Founder & CTO): MS Data Science (NED University); leads AI innovations across EdTech and recommendation systems; experience across San Francisco, Sydney, and UAE. Muktar Yusuf (Co-Founder & Director of Engineering): Full-stack and AI engineer; built and scaled 10+ SaaS apps; ensures a scalable, robust platform.',
    'pain_points': 'Launching the product this month due to ongoing delays; concerned that further postponement will undermine the purpose of building the product. Updating the EdVoya app using MCP to make it fast.',
    'next_goals': 'Secure investors and funding to kick off the first phase of launch, specifically marketing, so people become aware of the product and its value.',
    'email': 'saqlainmushtaque@ragioneer.com',
    'phone_number': '923012335058',
    'timezone': 'Asia/Karachi',
    'linkedin_profile': 'https://linkedin.com/in/saqlain-mushtaque',
    'graduate_school': 'University of Karachi',
    'undergraduate_school': 'University of Karachi',
    'other_schools': '',
    'highest_degree': 'BSc (Hons) in Space Science',
    'recent_employer': 'Ragioneer',
    'penultimate_employer': 'Orion Tech Solutions',
    'employers_last_10_years': 'Computer Teacher; SkipQ; Orion Tech Solutions; Ragioneer',
    'city': 'Karachi',
    'state': 'Sindh',
    'country': 'Pakistan',
    'entrepreneurial_experience': ['Not Specified'],
    'pre_accelerators': 'None',
    'gender': 'Male',
    'race': 'South East Asian or South East Asian American',
    'ethnicity': 'South Asian',
    'religion': '',
    'nationality': '',
    'interests': [],
    'name_of_start_up': 'EdVoya',
    'about_start_up': 'EdVoya is an AI-powered platform that connects students with global education opportunities, providing personalized program recommendations, conversational guidance through the application process, eligibility checks, alternative pathways, and end-to-end support from discovery to visa assistance, with optional human consultations.',
    'product_stages': 'Pre-seed',
    'industry': ['Edtech', 'AI'],
    'monthly_recurring_revenue': 'Between $15,000-$50,000',
    'users': '',
    'foundername': 'Saqlain Mushtaque',
    'prominent_investor_bios': 'None',
    'fund_raised': '$0-$100,000',
    'mvp': True,
    'name_of_co_founders': 'Aqib Tariq, Saqlain Mushtaque, Yusuf Olamilekan Muktar',
    'problem': 'Students seeking to study abroad face information overload, lack of guidance on where to start and how to navigate applications, difficulty matching programs to their goals and interests, and complex, varying requirements and deadlines across universities.',
    'solution': "An AI-driven platform that personalizes recommendations based on user profiles, goals, academic scores, and financial situations; provides conversational, step-by-step guidance; performs eligibility checks for specific programs and advises next steps; and suggests alternative pathways for users who don't meet requirements, offering end-to-end support from discovery through applications and visa processes, with optional human consultations.",
    'market': 'Over 5 million students study abroad annually; EdVoya targets approximately 1.5 million scholarship-seeking students globally, with an initial focus on developing countries such as Pakistan, India, and Nigeria. Capturing 1% of the target market (15,000 users) equates to about $4.5 million ARR.',
    'competitive_advantages': 'AI-driven personalization tailored to user profiles and goals; end-to-end ecosystem covering program discovery, application support, and visa guidance; optional human consultation for a hybrid approach; conversational interface simplifying complex processes; eligibility checks and alternative pathways; focused specifically on study-abroad applications (unlike general edtech platforms); higher scalability and lower cost compared to traditional consultants.',
    'good_investment_case': 'Large global demand for study abroad with a defined target of 1.5 million scholarship-seeking students, clear initial focus markets, and a scalable AI-first product. Revenue model is straightforward ($25/month subscription, $10 for add-on searches, $150/hour optional consultations) with targets of $25,000 MRR in 12 months and $300,000 ARR, plus partnerships with consultants and universities to accelerate adoption. Strong founding team with expertise in AI, SaaS, edtech, immigration consulting, and engineering, coupled with clear differentiation through end-to-end, personalized guidance and hybrid human support. Roadmap aims for rapid growth to $2.5M ARR in 3 years, supported by freemium acquisition, SEO, social, and referrals.',
    'use_of_fund': {},
    'capital_seeking': '$100,000-$150,000',
    'pre_money_valuation': '$900000-$1350000',
    'target_audience_insights': 'Students seeking scholarships and study-abroad opportunities, particularly in developing countries (initially Pakistan, India, and Nigeria); users needing personalized guidance to find matching programs, navigate requirements, and manage applications and visas.',
    'competitors': [
        {'name': 'Traditional Consultants', 'market_position': 'High-touch consulting services used for study-abroad applications', 'distinguishing_characteristics': 'High cost and low scalability'},
        {'name': 'General EdTech Platforms', 'market_position': 'Broad education platforms without a study-abroad specialization', 'distinguishing_characteristics': 'Lack of focus on study-abroad applications'},
        {'name': 'DIY Solutions', 'market_position': 'Self-service methods using fragmented online resources', 'distinguishing_characteristics': 'Fragmented and time-intensive'}
    ],
    'team_member_list': [],
    'team': '',
    'business_model': 'Consultancy for SaaS applications.',
    'transaction': '',
    'financials': 'MRR approximately $40,000/month',
    'visions': 'Make global education access seamless by using AI to match students with scholarships, admissions, and visa options, and guide them through the entire application journey.',
    'previous_investors': '',
    'company_website': 'https://edvoya.io',
    'company_type': 'start_up'
}

# Enable dev onboarding mode via environment variable
ONBOARDING_MODE = os.getenv("DEV_ONBOARDING_MODE", "true").lower() == "true"
FOUNDER_NAME = USER_STARTUP_DATA.get('foundername', 'Saqlain Mushtaque')


# Handle webhook from Retell server. This is used to receive events from Retell server.
# Including call_started, call_ended, call_analyzed
@app.post("/webhook")
async def handle_webhook(request: Request):
    try:
        post_data = await request.json()
        valid_signature = retell.verify(
            json.dumps(post_data, separators=(",", ":"), ensure_ascii=False),
            api_key=str(os.environ["RETELL_API_KEY"]),
            signature=str(request.headers.get("X-Retell-Signature")),
        )
        if not valid_signature:
            print(
                "Received Unauthorized",
                post_data["event"],
                post_data["data"]["call_id"],
            )
            return JSONResponse(status_code=401, content={"message": "Unauthorized"})
        if post_data["event"] == "call_started":
            print("Call started event", post_data["data"]["call_id"])
        elif post_data["event"] == "call_ended":
            print("Call ended event", post_data["data"]["call_id"])
        elif post_data["event"] == "call_analyzed":
            print("Call analyzed event", post_data["data"]["call_id"])
        else:
            print("Unknown event", post_data["event"])
        return JSONResponse(status_code=200, content={"received": True})
    except Exception as err:
        print(f"Error in webhook: {err}")
        return JSONResponse(
            status_code=500, content={"message": "Internal Server Error"}
        )


# Start a websocket server to exchange text input and output with Retell server. Retell server
# will send over transcriptions and other information. This server here will be responsible for
# generating responses with LLM and send back to Retell server.
@app.websocket("/llm-websocket/{call_id}")
async def websocket_handler(websocket: WebSocket, call_id: str):
    try:
        await websocket.accept()
        llm_client = LlmClient()

        # Send optional config to Retell server
        config = ConfigResponse(
            response_type="config",
            config={
                "auto_reconnect": True,
                "call_details": True,
            },
            response_id=1,
        )
        await websocket.send_json(config.__dict__)

        # Send first message to signal ready of server
        response_id = 0
        first_event = await llm_client.draft_begin_message(is_onboarding=ONBOARDING_MODE, user_startup_data=USER_STARTUP_DATA, founder_name=FOUNDER_NAME)
        await websocket.send_json(first_event.__dict__)

        async def handle_message(request_json):
            nonlocal response_id

            # There are 5 types of interaction_type: call_details, pingpong, update_only, response_required, and reminder_required.
            # Not all of them need to be handled, only response_required and reminder_required.
            if request_json["interaction_type"] == "call_details":
                # print(json.dumps(request_json, indent=2))
                return
            if request_json["interaction_type"] == "ping_pong":
                await websocket.send_json(
                    {
                        "response_type": "ping_pong",
                        "timestamp": request_json["timestamp"],
                    }
                )
                return
            if request_json["interaction_type"] == "update_only":
                return
            if (
                request_json["interaction_type"] == "response_required"
                or request_json["interaction_type"] == "reminder_required"
            ):
                response_id = request_json["response_id"]
                request = ResponseRequiredRequest(
                    interaction_type=request_json["interaction_type"],
                    response_id=response_id,
                    transcript=request_json["transcript"],
                )
                print(
                    f"""Received interaction_type={request_json['interaction_type']}, response_id={response_id}, last_transcript={request_json['transcript'][-1]['content']}"""
                )

                async for event in llm_client.draft_response(
                    request,
                    is_onboarding=ONBOARDING_MODE,
                    founder_name=FOUNDER_NAME if ONBOARDING_MODE else None,
                    user_startup_data=USER_STARTUP_DATA if ONBOARDING_MODE else None
                ):
                    await websocket.send_json(event.__dict__)
                    if request.response_id < response_id:
                        break  # new response needed, abandon this one

        async for data in websocket.iter_json():
            asyncio.create_task(handle_message(data))

    except WebSocketDisconnect:
        print(f"LLM WebSocket disconnected for {call_id}")
    except ConnectionTimeoutError as e:
        print("Connection timeout error for {call_id}")
    except Exception as e:
        print(f"Error in LLM WebSocket: {e} for {call_id}")
        await websocket.close(1011, "Server error")
    finally:
        print(f"LLM WebSocket connection closed for {call_id}")
