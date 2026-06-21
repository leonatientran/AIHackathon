import os
from uagents import Agent, Context
from anthropic import AsyncAnthropic
from models import PropertyMetrics

anthropic_client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# Set up the agent on port 8001
investment_valuator = Agent(
    name="investment_valuator",
    port=8001,
    seed="investment_valuator_seed_v1",
    endpoint=["http://127.0.0.1:8001/submit"],
)

print(f"\n---> COPY THIS ADDRESS FOR THE ZILLOW AGENT: {investment_valuator.address} <--- \n")

@investment_valuator.on_message(model=PropertyMetrics)
async def evaluate_investment(ctx: Context, sender: str, msg: PropertyMetrics):
    ctx.logger.info(f"Received metrics for {msg.address} from {sender[-6:]}")
    
    prompt = f"""
    You are an expert real estate investor. Evaluate this property:
    Address: {msg.address}
    Purchase Price: ${msg.price}
    Monthly Rent: ${msg.estimated_rent}
    Monthly Expenses: ${msg.monthly_expenses}
    
    1. Calculate the estimated monthly cash flow.
    2. Calculate the rough Cap Rate.
    3. Tell me if this is a good investment (Score it out of 10).
    Provide a concise, 3-4 sentence summary of your reasoning.
    """
    
    response = await anthropic_client.messages.create(
        model="claude-3-5-sonnet-20240620",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    
    ctx.logger.info(f"\n--- VALUATION RESULT ---\n{response.content[0].text}\n------------------------")

if __name__ == "__main__":
    investment_valuator.run()