from streamlit.testing.v1 import AppTest

def test_every_page():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    for page in ["Explore", "Models", "Predictions", "Data and cleaning", "Models"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    at.button[0].click().run()
    assert not at.exception and at.session_state.result
    at.sidebar.radio[0].set_value("Predictions").run()
    assert not at.exception and at.dataframe
