import os

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

# This runs on the server. WorkspaceClient signs in as the app, so there is no token in the code or the browser.
w = WorkspaceClient()
ENDPOINT = os.environ["SERVING_ENDPOINT"]

POLICY = """The late payment fee is $35, after 7 days.
Repayments can be paused for up to 3 months. Contact us within 14 days of a missed payment.
Personal loans can be repaid early at no extra cost."""


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if b.get("type") == "text")


st.title("Demo Bank assistant")
st.caption("A practice app with made-up policies.")
question = st.text_input("Ask about fees or repayments")

if question:
    try:
        with st.spinner("Checking the policy..."):
            reply = w.serving_endpoints.query(
                name=ENDPOINT,
                max_tokens=800,
                messages=[
                    ChatMessage(role=ChatMessageRole.SYSTEM, content=f"Answer in two sentences from this policy only. If it is not there, say you don't know.\n{POLICY}"),
                    ChatMessage(role=ChatMessageRole.USER, content=question),
                ],
            )
        st.write(text_of(reply.choices[0].message.content))
    except Exception as e:
        st.error("The assistant could not answer. Check that the app has Can Query on the endpoint.")
        print("Model call failed:", e)  # visible in the app logs, not to the user
