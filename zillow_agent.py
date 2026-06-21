import os
import asyncio
from uagents import Agent, Context
from anthropic import AsyncAnthropic
from models import PropertyMetrics, AnalyzePropertyRequest

anthropic_client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

VALUATOR_ADDRESS = "agent1..." 

zillow_analyzer = Agent(
    name="zillow_analyzer",
    port=8000,
    seed="zillow_analyzer_seed_v1",
    endpoint=["http://127.0.0.1:8000/submit"],
)

@zillow_analyzer.on_event("startup")
async def trigger_analysis(ctx: Context):
    await asyncio.sleep(3)
    
    sample_listing = """
    Beautiful house located at 123 Main St, Austin TX. 
    Currently listed for sale at $450,000. The Zestimate for rent is about $2,500/mo. 
    Expect property taxes around $6,000/year, HOA is $100/mo, and insurance is roughly $1,200/year.
    """
    
    # Send the raw data to itself to kickstart the pipeline
    await ctx.send(zillow_analyzer.address, AnalyzePropertyRequest(raw_zillow_data=sample_listing))

@zillow_analyzer.on_message(model=AnalyzePropertyRequest)
async def extract_zillow_data(ctx: Context, sender: str, msg: AnalyzePropertyRequest):
    ctx.logger.info("Extracting data via Claude Haiku...")
    
    prompt = f"""
    Extract the following real estate data from the provided Zillow text:
    Address, Purchase Price, Estimated Monthly Rent, and total Monthly Expenses (taxes, HOA, insurance).
    Format as exactly four numbers/strings separated by pipes: Address | Price | Rent | Expenses
    If a value isn't perfectly clear, estimate it reasonably based on the text. Only return the pipe-separated string.
    
    Zillow Data: {msg.raw_zillow_data}
    """
    
    response = await anthropic_client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}]
    )
    
    try:
        parsed = response.content[0].text.split('|')
        metrics = PropertyMetrics(
            address=parsed[0].strip(),
            price=float(parsed[1].strip().replace('$', '').replace(',', '')),
            estimated_rent=float(parsed[2].strip().replace('$', '').replace(',', '')),
            monthly_expenses=float(parsed[3].strip().replace('$', '').replace(',', ''))
        )
        ctx.logger.info(f"Sending formatted metrics for {metrics.address} to Valuator...")
        
        await ctx.send(VALUATOR_ADDRESS, metrics)
        
    except Exception as e:
        ctx.logger.error(f"Failed to parse: {e}")

if __name__ == "__main__":
    zillow_analyzer.run()