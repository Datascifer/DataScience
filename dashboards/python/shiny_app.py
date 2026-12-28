"""Shiny for Python starter for comparing the highest export days."""

from ledger import daily, sites, summary
from shiny import App, reactive, render, ui

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_select("site", "Site", sites),
        ui.input_radio_buttons("days", "Days", ["7", "30", "90"], selected="30"),
        ui.p(
            "Synthetic data · Energy in kWh. Value uses 18¢ on site and 7¢ for exports."
        ),
    ),
    ui.value_box("Portfolio", ui.output_text("total"), theme="bg-dark"),
    ui.card(
        ui.card_header("Daily records · highest export first"),
        ui.output_data_frame("records"),
    ),
    title="Current / Export explorer",
)


def server(input, output, session):
    @reactive.calc
    def selected():
        return daily(input.site(), int(input.days()))

    @render.text
    def total():
        return summary(selected())

    @render.data_frame
    def records():
        frame = selected().sort_values("exported", ascending=False).reset_index()
        frame["date"] = frame.date.dt.strftime("%Y-%m-%d")
        return render.DataGrid(frame, filters=True)


app = App(app_ui, server)
