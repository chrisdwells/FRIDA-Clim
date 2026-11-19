import pandas as pd
import numpy as np
import os

from dotenv import load_dotenv
load_dotenv()

output_ensemble_size = int(os.getenv("POSTERIOR_SAMPLES"))

indir = "../../data/frida_clim_output"
outdir = "../../data/processed_for_frida"

emissions_data = pd.read_csv(f"{indir}/hist-ext_CO2_emissions.csv")
years = emissions_data["Year"].values

emissions = np.full((len(years), output_ensemble_size), np.nan)

for i in range(output_ensemble_size):
    colname = f'="Run {i+1}: CO2 Forcing.CO2 Emissions[1]"'
    emissions[:, i] = emissions_data[colname].values

pulse_year = 2027
pulse_size = 100 * 3670

pulse_idx = np.where(years == pulse_year)[0][0]

# esm-hist-ext-CO2pulse
emissions_pulse = emissions.copy()
emissions_pulse[pulse_idx, :] += pulse_size

emissions_out = pd.DataFrame(
    {
        f"Emissions.CO2 Emissions from Fossil use[{i+1}]": emissions_pulse[:, i]
        for i in range(output_ensemble_size)
    },
    index=years
)

emissions_out.index.name = "Year"
emissions_out.to_csv(f"{outdir}/esm-hist-ext-CO2pulse_CO2_emissions.csv")


# esm-hist-ext-cdr-pulse
emissions_cdr = emissions.copy()
emissions_cdr[pulse_idx, :] -= pulse_size

emissions_out = pd.DataFrame(
    {
        f"Emissions.CO2 Emissions from Fossil use[{i+1}]": emissions_cdr[:, i]
        for i in range(output_ensemble_size)
    },
    index=years
)

emissions_out.index.name = "Year"
emissions_out.to_csv(f"{outdir}/esm-hist-ext-cdr-pulse_CO2_emissions.csv")


# Other hist-ext inputs
hist_ext = pd.read_csv(f"{outdir}/hist-ext.csv")

hist_ext = hist_ext.drop(
    columns=["CO2 Forcing.Atmos CO2 exogenous"]
)

hist_ext.to_csv(f"{outdir}/esm-hist-ext.csv", index=False)


#%%

gmst_data = pd.read_csv(f"{indir}/hist-ext.csv")

gmst = np.full((len(gmst_data["Year"]), output_ensemble_size), np.nan)

for i in range(output_ensemble_size):
    colname = f'="Run {i+1}: Energy Balance Model.Surface Temperature Anomaly[1]"'
    gmst[:, i] = gmst_data[colname].values

years_gmst = gmst_data["Year"].values

# hist-ext-carbon_GMST
gmst_out = pd.DataFrame(
    {
        f"Energy Balance Model.GMST exog[{i+1}]": gmst[:, i]
        for i in range(output_ensemble_size)
    },
    index=years_gmst
)

gmst_out.index.name = "Year"
gmst_out.to_csv(f"{outdir}/hist-ext-carbon_GMST.csv")


# hist-ext-climstep-carbon
gmst_climstep = gmst.copy()

climstep_year = 2027
climstep_idx = years_gmst >= climstep_year

gmst_climstep[climstep_idx, :] += 0.1

gmst_out = pd.DataFrame(
    {
        f"Energy Balance Model.GMST exog[{i+1}]": gmst_climstep[:, i]
        for i in range(output_ensemble_size)
    },
    index=years_gmst
)

gmst_out.index.name = "Year"
gmst_out.to_csv(f"{outdir}/hist-ext-climstep-carbon_GMST.csv")
