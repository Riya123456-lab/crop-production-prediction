"""Headless verification of all nine Streamlit pages using bundled files."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent / "Streamlit" / "streamlit_app.py"


# Assert that the Streamlit test run contains no exceptions or error messages.
def check(at, label):
    # Streamlit can return an error element instead of raising a normal Python
    # exception, so check both.
    assert not at.exception, f"{label}: {list(at.exception)}"
    assert not at.error, f"{label}: {list(at.error)}"
    print(f"PASS: {label}", flush=True)


# Launch the Streamlit app in its test harness and check navigation and interactions.
def main():
    # Use the reproducible CSV-mode harness; live MySQL is deliberately a separate
    # manual check.
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    check(at, "startup")
    assert at.metric[0].value == "44,242"
    assert at.metric[1].value == "47,538,047,576"
    at.sidebar.multiselect[0].set_value(["India"])
    at.sidebar.multiselect[1].set_value(["Rice"])
    at.sidebar.slider[0].set_value((2019, 2022)).run()
    check(at, "India/Rice/2019–2022 filters")
    assert at.metric[0].value == "4"
    assert at.metric[1].value == "762,661,000"
    at.sidebar.button[0].click().run()
    check(at, "reset filters")
    assert at.metric[0].value == "44,242"
    pages = list(at.sidebar.radio[1].options)
    for page in pages:
        at.sidebar.radio[1].set_value(page).run()
        check(at, page)
        if page == "Crop Prediction":
            at.selectbox[0].set_value("India").run()
            at.selectbox[1].set_value("Rice").run()
            at.number_input[1].set_value(100.0)
            at.number_input[2].set_value(3000.0)
            at.button[0].click().run()
            check(at, "India/Rice: 100 ha, 3,000 kg/ha — prediction")
            assert at.metric[0].value == "300.00"
            assert len(at.metric) == 2
            print(
                f"Formula: {at.metric[0].value} t; regression: {at.metric[1].value} t"
            )
    print("All nine pages executed without Streamlit exceptions or errors.")
    print("Live MySQL and browser map rendering are separate manual checks.")


if __name__ == "__main__":
    main()
