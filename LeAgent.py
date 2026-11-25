import agents 
from agents import Agent, Runner, RunConfig, MultiProvider, function_tool
from openai import AsyncOpenAI
import ddgs
client=AsyncOpenAI(base_url="http://127.0.0.1:9931/v1",api_key="hi")
agents.set_default_openai_client(client)

@function_tool()
def web_search(query:str):
    """Searches the web"""
    return "\n".join([result['body'] for result in ddgs.DDGS().text(query)])


agent = Agent(name="Bobert", instructions="You are an assistant that can do anything.", model="mradermacher/Starlight-Flash-i1-GGUF:Q4_K_M", tools=[web_search])
r= Runner.run_sync(agent,input("> "),run_config=RunConfig(model_provider=MultiProvider(openai_base_url="http://127.0.0.1:9931/v1",openai_api_key="hi", unknown_prefix_mode="model_id")))
print(r.final_output)
