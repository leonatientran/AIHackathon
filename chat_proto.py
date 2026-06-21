"""
ASI:One / Agentverse-compatible chat protocol for the San Jose Housing Research Agent.

Any text message the agent receives triggers a fresh pull of the San Jose
housing snapshot (ZHVI + ZORI), which is sent back as the reply.
"""

from datetime import datetime
from uuid import uuid4

from uagents import Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    StartSessionContent,
    TextContent,
    chat_protocol_spec,
)

from housing_research import get_san_jose_housing_report

chat_proto = Protocol(spec=chat_protocol_spec)


def _text_chat(text: str, end_session: bool = True) -> ChatMessage:
    content = [TextContent(type="text", text=text)]
    if end_session:
        content.append(EndSessionContent(type="end-session"))
    return ChatMessage(timestamp=datetime.utcnow(), msg_id=uuid4(), content=content)


@chat_proto.on_message(ChatMessage)
async def handle_message(ctx: Context, sender: str, msg: ChatMessage):
    # Always acknowledge receipt first.
    await ctx.send(
        sender,
        ChatAcknowledgement(timestamp=datetime.utcnow(), acknowledged_msg_id=msg.msg_id),
    )

    for item in msg.content:
        if isinstance(item, StartSessionContent):
            ctx.logger.info(f"Chat session started with {sender}")
            continue

        if isinstance(item, TextContent):
            ctx.logger.info(f"Housing query from {sender}: {item.text}")
            try:
                report = get_san_jose_housing_report()
            except Exception as e:  # noqa: BLE001
                report = f"Sorry, I couldn't pull San Jose housing data right now ({e})."
            await ctx.send(sender, _text_chat(report))


@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    # Not tracking read receipts for this agent.
    pass
