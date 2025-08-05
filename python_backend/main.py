# python_backend/main.py
import sys
print("PYTHON SANITY CHECK: main.py has started.", file=sys.stderr)
sys.stderr.flush() # Ensure this message is sent immediately
import json
import logging
from .agent import VSAgent # Correct relative import
from langchain_core.messages import HumanMessage, ToolMessage

# Configure logging for the main script
# Log messages will be sent to sys.stderr, which VS Code captures in its Output channel
logging.basicConfig(
    level=logging.DEBUG, # Set to logging.DEBUG for more verbose output
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr # Direct logs to stderr
)
logger = logging.getLogger(__name__)

# In python_backend/main.py

def main():
    """
    Main entry point for the Python backend process.
    Handles communication with the VS Code extension via stdin/stdout.
    """
    logger.info("MAIN: Python backend started. Waiting for messages from VS Code extension...")

    try:
        agent = VSAgent()
        logger.info("MAIN: VSAgent instance created successfully.")
    except Exception as e:
        logger.critical("MAIN: Failed to initialize VSAgent. Exiting. Error: %s", e, exc_info=True)
        send_to_vscode({"command": "receiveMessage", "text": f"Agent startup failed: {e}", "sender": "error"})
        sys.exit(1)

    # In-memory conversation history.
    conversation_history = []
    logger.info("MAIN: Conversation history initialized.")

    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                logger.info("MAIN: stdin stream closed. Shutting down.")
                break
            
            message_json = line.strip()
            if not message_json:
                continue

            parsed_message = json.loads(message_json)
            command = parsed_message.get('command')
            
            if command == 'process_message':
                user_text = parsed_message.get('text')
                logger.info("MAIN: Received 'process_message' for text: %s", user_text)

                # Append user message to history
                conversation_history.append(HumanMessage(content=user_text))
                send_to_vscode({"command": "showTyping"})

                # Invoke the agent with the current conversation history
                response = agent.invoke(conversation_history)
                
                # The agent will return a message. We must append it to history.
                # If it has tool calls, we'll handle them. If not, it's a final answer.
                conversation_history.append(response)

                if response.tool_calls:
                    logger.info("MAIN: Agent responded with tool calls.")
                    # It's a tool call request. Relay to the extension.
                    for tool_call in response.tool_calls:
                        send_to_vscode({
                            "command": "tool_call",
                            "tool_name": tool_call['name'],
                            "tool_args": tool_call['args'],
                            "tool_call_id": tool_call['id']
                        })
                    # We don't hide typing yet, we are waiting for the tool result.
                else:
                    logger.info("MAIN: Agent responded with a final answer.")
                    # It's a final answer. Send to webview and hide typing.
                    send_to_vscode({"command": "receiveMessage", "text": response.content, "sender": "bot"})
                    send_to_vscode({"command": "hideTyping"})


            elif command == 'tool_result':
                tool_call_id = parsed_message.get('tool_call_id')
                tool_output = parsed_message.get('output')
                logger.info("MAIN: Received 'tool_result' for tool_call_id: %s", tool_call_id)

                # Append the tool result to the conversation history
                tool_message = ToolMessage(content=str(tool_output), tool_call_id=tool_call_id)
                conversation_history.append(tool_message)
                
                # Now, re-invoke the agent with the updated history so it can process the tool's output
                logger.info("MAIN: Re-invoking agent after tool result.")
                response = agent.invoke(conversation_history)
                conversation_history.append(response)

                if response.tool_calls:
                     logger.warning("MAIN: Agent requested another tool call immediately. This is supported.")
                     for tool_call in response.tool_calls:
                        send_to_vscode({
                            "command": "tool_call",
                            "tool_name": tool_call['name'],
                            "tool_args": tool_call['args'],
                            "tool_call_id": tool_call['id']
                        })
                else:
                    # It's the final answer after processing the tool result.
                    logger.info("MAIN: Agent provided final answer after tool result.")
                    send_to_vscode({"command": "receiveMessage", "text": response.content, "sender": "bot"})
                    send_to_vscode({"command": "hideTyping"})

        except json.JSONDecodeError as e:
            logger.error("MAIN: Failed to decode JSON from stdin: %s. Line was: %s", e, line.strip())
        except Exception as e:
            logger.critical("MAIN: Unhandled error in main loop: %s", e, exc_info=True)
            send_to_vscode({"command": "receiveMessage", "text": f"Internal Agent Error: {e}", "sender": "error"})

# The send_to_vscode function remains the same

    logger.info("MAIN: Python backend shutting down.")
    sys.exit(0) # Exit cleanly

def send_to_vscode(message: dict):
    """
    Sends a JSON message to the VS Code extension via stdout.
    """
    try:
        json_message = json.dumps(message)
        sys.stdout.write(json_message + '\n')
        sys.stdout.flush() # Crucial to send the message immediately
        logger.debug("MAIN: Sent message to stdout: %s", json_message)
    except Exception as e:
        logger.error("MAIN: Failed to send message to VS Code via stdout: %s. Message: %s", e, message, exc_info=True)

if __name__ == "__main__":
    main()