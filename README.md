# retell-custom-llm-python-demo

This is a sample demo repo to show how to have your own LLM plugged into Retell.

This repo uses `Azure OpenAI` endpoint. Feel free to contribute to make
this demo more realistic.

## Steps to run in localhost

1. Create and activate virtual environment (recommended)

```bash
# For Linux/Mac/WSL
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Fill out the API keys in `.env` file:

```env
AZURE_OPENAI_API_KEY=your_azure_openai_api_key
AZURE_OPENAI_ENDPOINT=your_azure_openai_endpoint
AZURE_API_VERSION=2024-02-15-preview
GPT_4_1_DEPLOYMENT_NAME=gpt-4.1
RETELL_API_KEY=your_retell_api_key
```

4. In another terminal, use ngrok to expose this port to public network

```bash
ngrok http 8080
```

5. Start the FastAPI server

```bash
# Option 1: Using the run script
./run.sh

# Option 2: Direct uvicorn command
uvicorn app.server:app --reload --host 0.0.0.0 --port 8080
```

You should see a fowarding address like
`https://dc14-2601-645-c57f-8670-9986-5662-2c9a-adbd.ngrok-free.app`, and you
are going to take the hostname `dc14-2601-645-c57f-8670-9986-5662-2c9a-adbd.ngrok-free.app`, prepend it with `wss://`, postpend with
`/llm-websocket` (the route setup to handle LLM websocket connection in the code) to create the url to use in the [dashboard](https://beta.retellai.com/dashboard) to create a new agent. Now
the agent you created should connect with your localhost.

The custom LLM URL would look like
`wss://dc14-2601-645-c57f-8670-9986-5662-2c9a-adbd.ngrok-free.app/llm-websocket`

## Run in prod

To run in prod, you probably want to customize your LLM solution, host the code
in a cloud, and use that IP to create agent.
