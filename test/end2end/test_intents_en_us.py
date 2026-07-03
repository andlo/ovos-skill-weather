"""End-to-end intent-routing tests for ovos-skill-weather (en-US).

Each case feeds an utterance through a MiniCroft stack and asserts it routes
to the expected ``.intent`` handler. Coverage spans current conditions, the
precipitation forecast, temperature queries with a ``{location}`` slot, and the
multi-day forecast variants.

All cases share a single MiniCroft: the padatious pipeline trains a model per
intent on load, which is slow, so the stack is booted once for the whole module
rather than per test class.

Run: pytest test/end2end/ -v
"""
import time
from unittest import TestCase

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovoscope import get_minicroft

SKILL_ID = "ovos-skill-weather.openvoiceos"
LANG = "en-US"

# Exact expansions score conf 1.0 (the -high band); the {location} slot
# variants land lower, so register both padatious bands.
PIPELINE = [
    "ovos-padatious-pipeline-plugin-high",
    "ovos-padatious-pipeline-plugin-medium",
]


class TestIntentRouting(TestCase):
    """Padatious intent routing for the en-US weather intents."""

    @classmethod
    def setUpClass(cls):
        # Padatious trains a model per intent on load; on CI runners this can
        # take well over the default 60s, so allow a generous READY window.
        cls.minicroft = get_minicroft([SKILL_ID], max_wait=300)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "minicroft", None):
            cls.minicroft.stop()

    def _assert_intent(self, utterance: str, *intent_files: str):
        """Assert ``utterance`` routes to any of ``intent_files``.

        Passing more than one accepts any of them, for utterances that
        legitimately match several intent templates (e.g. a dated rain
        query fits both the precipitation and daily-forecast intents).
        """
        matched = []
        handlers = {}
        for intent_file in intent_files:
            topic = f"{SKILL_ID}:{intent_file}"
            handler = (lambda name: lambda msg: matched.append(name))(intent_file)
            handlers[topic] = handler
            self.minicroft.bus.on(topic, handler)
        try:
            session = Session(f"e2e-en_us-{intent_files[0]}-{hash(utterance)}")
            session.lang = LANG
            session.pipeline = PIPELINE
            # The matcher iterates these; some bus-client builds default them
            # to None, so pin them to empty lists explicitly.
            session.blacklisted_skills = []
            session.blacklisted_intents = []
            self.minicroft.bus.emit(Message(
                "recognizer_loop:utterance",
                {"utterances": [utterance], "lang": LANG},
                {"session": session.serialize()},
            ))
            deadline = time.monotonic() + 15
            while not matched and time.monotonic() < deadline:
                time.sleep(0.2)
        finally:
            for topic, handler in handlers.items():
                self.minicroft.bus.remove(topic, handler)
        self.assertTrue(
            matched,
            f"{utterance!r} did not route to any of {intent_files}",
        )

    def test_whats_the_weather(self):
        self._assert_intent("what's the weather", "current_weather.intent")

    def test_how_is_the_weather(self):
        self._assert_intent("how is the weather", "current_weather.intent")

    def test_when_will_it_rain_next(self):
        self._assert_intent("when will it rain next", "next_rain.intent")

    def test_when_is_the_next_rain(self):
        self._assert_intent("when is the next rain", "next_rain.intent")

    def test_temperature_in_madrid(self):
        self._assert_intent("what's the temperature in madrid", "current_temperature.intent")

    def test_current_temperature_update(self):
        self._assert_intent("current temperature update", "current_temperature.intent")

    def test_will_it_rain_tomorrow(self):
        # A dated rain query fits both the precipitation and daily-forecast intents.
        self._assert_intent(
            "will it rain tomorrow", "is_rain.intent", "daily_forecast.intent"
        )

    def test_three_day_forecast(self):
        self._assert_intent("what's the 3 day forecast", "N_days_forecast.intent")

    def test_seven_day_forecast(self):
        self._assert_intent("what's the 7 day forecast", "N_days_forecast.intent")
