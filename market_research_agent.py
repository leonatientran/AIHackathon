"""
San Jose Housing Research Agent

A uAgent that researches the San Jose-Sunnyvale-Santa Clara, CA housing
market using Zillow Research's public data (ZHVI home values, ZORI rents).

- Chat with it directly via ASI:One / the Agentverse chat UI (any message
  triggers a fresh report).
- Other agents can also send a structured HousingQuery message and get back
  a HousingReport.
- It refreshes and logs a snapshot once a day automatically.
"""

from uagents import Agent, Context, Model

from chat_proto import chat_proto
from housing_research import get_san_jose_housing_report

agent = Agent()


class HousingQuery(Model):
    pass


class HousingReport(Model):
    report: str


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"San Jose Housing Research Agent started: {agent.address}")
    try:
        ctx.logger.info(get_san_jose_housing_report())
    except Exception as e:  # noqa: BLE001
        ctx.logger.exception(f"Startup data fetch failed: {e}")


@agent.on_interval(period=86400.0)  # once a day
async def daily_refresh(ctx: Context):
    try:
        ctx.logger.info("Daily refresh:\n" + get_san_jose_housing_report())
    except Exception as e:  # noqa: BLE001
        ctx.logger.exception(f"Daily refresh failed: {e}")


@agent.on_message(model=HousingQuery, replies=HousingReport)
async def handle_query(ctx: Context, sender: str, msg: HousingQuery):
    try:
        report = get_san_jose_housing_report()
    except Exception as e:  # noqa: BLE001
        report = f"Error fetching housing data: {e}"
    await ctx.send(sender, HousingReport(report=report))


agent.include(chat_proto, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
