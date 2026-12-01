"""CLI.
  python -m loanagents.cli review data/applicants/jane_doe
  python -m loanagents.cli chat data/applicants/jane_doe "Why was my application referred?"
"""
import argparse

from .chatbot import ApplicantChatbot
from .orchestrator import process_application, report_text


def main() -> None:
    p = argparse.ArgumentParser(description="AI loan processing demo")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="Run the agent pipeline on an application folder")
    r.add_argument("folder")
    c = sub.add_parser("chat", help="Ask the RAG chatbot about an application")
    c.add_argument("folder")
    c.add_argument("question", nargs="?")
    a = p.parse_args()
    if a.cmd == "review":
        print(report_text(process_application(a.folder)))
        return
    bot = ApplicantChatbot(a.folder)
    if a.question:
        print(bot.ask(a.question))
        return
    print("Ask a question (blank line to quit).")
    while (q := input("> ").strip()):
        print(bot.ask(q))


if __name__ == "__main__":
    main()
