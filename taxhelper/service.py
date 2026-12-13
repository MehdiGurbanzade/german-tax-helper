"""Runs the workflow for one letter or question and collects the result for the UI and the evaluation."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from taxhelper.config import Settings
from taxhelper.pipeline import build_workflow
from taxhelper.retrieval import LawRetriever

APP_NAME = "taxhelper"
USER_ID = "local_user"
LANGUAGES = {"de": "German", "en": "English"}


@dataclass
class Explanation:
    answer: str
    analysis: dict
    sources: list[dict]
    citation_check: dict
    number_check: dict
    judge: dict | None
    rounds: int
    warning: str | None
    seconds: float
    steps: list[str] = field(default_factory=list)


class TaxHelper:
    def __init__(self, settings: Settings):
        self.retriever = LawRetriever(settings)
        self.workflow = build_workflow(settings, self.retriever)
        self.sessions = InMemorySessionService()
        self.runner = Runner(app_name=APP_NAME, agent=self.workflow, session_service=self.sessions)

    async def explain(self, text: str, language_code: str,
                      on_step: Callable[[str], None] | None = None) -> Explanation:
        """on_step is called with the name of every finished step, so the UI can show progress."""
        session = await self.sessions.create_session(
            app_name=APP_NAME, user_id=USER_ID, state={"language": LANGUAGES[language_code]})
        message = types.Content(role="user", parts=[types.Part(text=text)])
        started = time.time()
        steps = []
        async for event in self.runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
            step = _step_name(event)
            if step and (not steps or steps[-1] != step):
                steps.append(step)
                if on_step:
                    on_step(step)

        state = (await self.sessions.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=session.id)).state
        return Explanation(
            answer=state.get("answer", ""),
            analysis=state.get("analysis", {}),
            sources=state.get("sources", []),
            citation_check=state.get("citation_check", {}),
            number_check=state.get("number_check", {}),
            judge=state.get("judge"),
            rounds=state.get("round", 1),
            warning=state.get("warning"),
            seconds=time.time() - started,
            steps=steps,
        )

    def close(self) -> None:
        self.retriever.close()


def _step_name(event) -> str | None:
    if event.node_info and event.node_info.path:
        return event.node_info.path.split("/")[-1]
    return event.author
