import pandas as pd
import numpy as np
import os

from dotenv import load_dotenv
load_dotenv()

# this makes the tipmip style expt emissions (esm-up2p0 etc)
# ie we get TCRE from flat10, apply as constant emissions

output_ensemble_size = int(os.getenv("POSTERIOR_SAMPLES"))

indir = "../../data/frida_clim_output"
outdir = "../../data/processed_for_frida"

scenario = "esm-flat10"
output_name = "esm-tipmip"

def load_frida(var):
    def process(df):
        var_out = np.full(
            (len(df["Year"]), output_ensemble_size),
            np.nan
        )

        for i in range(output_ensemble_size):
            colname = f'="Run {i+1}: {var}[1]"'
            var_out[:, i] = df[colname]

        return var_out

    return process


data = pd.read_csv(f"{indir}/{scenario}.csv")
years = data["Year"].values
gmst = load_frida(
    "Energy Balance Model.Surface Temperature Anomaly"
)(data)

# window is from 90-110 years into ems ie 1750 plus 100 year spinup plus 90-110
y1 = 90 + 1750 + 100
y2 = 110 + 1750 + 100

period = (years >= y1) & (years <= y2)
tcre = np.nanmean(gmst[period, :])

emissions_rate = 0.2 / (tcre / 100) * 3.664 * 1000

out_df = pd.DataFrame(
    {
        "Emissions.CO2 Emissions from Fossil use": emissions_rate
    },
    index=years
)

out_df.index.name = "Year"
out_df.to_csv(f"{outdir}/{output_name}.csv")