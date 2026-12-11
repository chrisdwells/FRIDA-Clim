import pandas as pd
import numpy as np
import copy
import importlib.util
from pathlib import Path
import sys

from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise
import os
from dotenv import load_dotenv
load_dotenv()

# makes the csvs with anthropogenic forcings for the protocol v3.0 extra CTAP
# scenarios - have to construct them as per the protocol


# note this is a bit hacky - you have to use a modified version of fill_from.py (in utils/)
modified_file = (
    Path(__file__).resolve().parents[1]
    / "utils"
    / "fill_from.py"
)

spec = importlib.util.spec_from_file_location(
    "fair.io.fill_from",
    modified_file
)

modified_fill_from = importlib.util.module_from_spec(spec)
sys.modules["fair.io.fill_from"] = modified_fill_from
spec.loader.exec_module(modified_fill_from)

FAIR.fill_from_rcmip = modified_fill_from.fill_from_rcmip

#%%

rcmip_version = os.getenv("RCMIP_VERSION")
rcmip_version_folder = rcmip_version.replace(".", "_").upper()

# need scenariomip data and the protocol data here
scenariomip_dir = (
    '../../../scenariomip_files/rcmip-phase-3-scenariomip-main/ScenarioMIP'
)
protocol_dir = (
    f'../../../RCMIP3_protocol_bundle_{rcmip_version_folder}/'
    'RCMIP3_input_datafiles'
)

outdir = '../../data/processed_for_frida'

# hacky here as the version hasn't been bumped..

data_scenmip = pd.read_csv(
    f'{scenariomip_dir}/rcmip_phase3_emissions_ScenarioMIP_v3.0.1.csv'
)

conc_scenmip = pd.read_csv(
    f'{scenariomip_dir}/rcmip_phase3_concentrations_ScenarioMIP_v3.0.1.csv'
)

forcing_file = (
    f'{scenariomip_dir}/rcmip_phase3_forcing_ScenarioMIP_v3.0.1.csv'
)


data_protocol = pd.read_csv(
    f'{protocol_dir}/rcmip_phase3_emissions_{rcmip_version}.csv'
)

conc_protocol = pd.read_csv(
    f'{protocol_dir}/rcmip_phase3_concentrations_{rcmip_version}.csv'
)


data_in = pd.concat(
    [data_scenmip, data_protocol],
    ignore_index=True,
)

conc_in = pd.concat(
    [conc_scenmip, conc_protocol],
    ignore_index=True,
)

#%%
conc_driven_scens = [
    "VL-CF",
    "ssp2com-cmip7",
]

esm_scens = [
    "VL-CF",
    "VL-CTAP",
    "ML-CTAP",
    "HL-CTAP",
    "VL-CF-CTAP",
    "ssp2com-cmip7",
]

allghg_scens = [
    "VL-CF",
    "VL-CTAP",
    "ML-CTAP",
    "HL-CTAP",
    "VL-CF-CTAP",
    "ssp2com",
    "ssp2com-cmip7",
]

# Everything comes from the parent scenario except fossil CO2,
# which comes from the CTAP experiment itself.

fossil_co2_var = "Emissions|CO2|Energy and Industrial Processes"

ctap_defs = {
    "VL-CTAP": {
        "parent": "scen7-VL",
        "co2_source": "esm-VL-CTAP",
    },
    "ML-CTAP": {
        "parent": "scen7-ML",
        "co2_source": "esm-ML-CTAP",
    },
    "HL-CTAP": {
        "parent": "scen7-HL",
        "co2_source": "esm-HL-CTAP",
    },
    "VL-CF-CTAP": {
        "parent": "VL-CF",
        "co2_source": "esm-VL-CF-CTAP",
    },
}

new_rows = []

for target, defs in ctap_defs.items():

    parent_rows = data_in[
        data_in["Scenario"] == defs["parent"]
    ].copy()

    parent_rows = parent_rows[
        parent_rows["Variable"] != fossil_co2_var
    ]

    co2_rows = data_in[
        (data_in["Scenario"] == defs["co2_source"])
        &
        (data_in["Variable"] == fossil_co2_var)
    ].copy()

    if len(parent_rows) == 0:
        print(f"WARNING: no parent emissions for {target}")
        continue

    if len(co2_rows) == 0:
        print(f"WARNING: no CTAP fossil CO2 emissions for {target}")
        continue

    parent_rows["Scenario"] = target
    co2_rows["Scenario"] = target

    new_rows.append(
        pd.concat([parent_rows, co2_rows])
    )

# special case for ssp2com
ssp2com_rows = data_in[
    data_in["Scenario"] == "esm-allGHG-ssp2com"
].copy()

ssp2com_rows["Scenario"] = "ssp2com"

new_rows.append(ssp2com_rows)

data_in = pd.concat(
    [data_in] + new_rows,
    ignore_index=True,
)

# Concentrations
# CTAP experiments use concentrations from the corresponding
# non-CTAP scenario.

conc_aliases = {
    "VL-CTAP": "scen7-VL",
    "ML-CTAP": "scen7-ML",
    "HL-CTAP": "scen7-HL",
    "VL-CF-CTAP": "VL-CF",
}

new_rows = []

for target, source in conc_aliases.items():

    rows = conc_in[
        conc_in["Scenario"] == source
    ].copy()

    if len(rows) == 0:
        print(f"WARNING: no concentration data for {source}")
        continue

    rows["Scenario"] = target
    new_rows.append(rows)

conc_in = pd.concat(
    [conc_in] + new_rows,
    ignore_index=True,
)

patched_emissions_file = f"{outdir}/tmp_emissions.csv"
patched_concentration_file = f"{outdir}/tmp_concentrations.csv"

data_in.to_csv(
    patched_emissions_file,
    index=False,
)

conc_in.to_csv(
    patched_concentration_file,
    index=False,
)
#%%
start_year = 1750
end_year = 2500
n_years = end_year - start_year + 1

scens = [
        # 'scen7-H', 'scen7-HL', 'scen7-M', 'scen7-ML', 'scen7-L', 'scen7-VL', 
        # 'scen7-LN', 'esm-allGHG-scen7-H-CH4L', 'esm-allGHG-scen7-L-CH4H',
         
        "VL-CF",
        "VL-CTAP",
        "ML-CTAP", 
        "HL-CTAP", 
        "VL-CF-CTAP", 
        "ssp2com",   
        "ssp2com-cmip7",
        
         ]

        # "VL-CF", "esm-VL-CF", "esm-allGHG-VL-CF", 
        # "esm-VL-CTAP", "esm-allGHG-VL-CTAP", 
        # "esm-ML-CTAP", "esm-allGHG-ML-CTAP", 
        # "esm-HL-CTAP", "esm-allGHG-HL-CTAP", 
        # "esm-VL-CF-CTAP", "esm-allGHG-VL-CF-CTAP", 
        # "esm-allGHG-ssp2com",  
        
# Make the HFC emissions back-calculated from concentrations
# Note this is a bit hacky - you have to use a modified version of fill_from.py (in utils/)

f_gases = ['CF4', 'C2F6', 'C3F8', 'c-C4F8', 'C4F10', 'C5F12',
       'C6F14', 'C6F14', 'C7F16', 'C8F18', 'NF3', 'SF6', 'SO2F2', 'HFC-125',
       'HFC-134a', 'HFC-143a', 'HFC-152a', 'HFC-227ea', 'HFC-23',
       'HFC-236fa', 'HFC-245fa', 'HFC-32', 'HFC-365mfc', 'HFC-4310mee']

# source: Hodnebrog et al 2020 https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2019RG000691
radeff = {
    'HFC-125':      0.23378,
    'HFC-134a':     0.16714,
    'HFC-143a':     0.168,
    'HFC-152a':     0.10174,
    'HFC-227ea':    0.27325,
    'HFC-23':       0.19111,
    'HFC-236fa':    0.25069,
    'HFC-245fa':    0.24498,
    'HFC-32':       0.11144,
    'HFC-365mfc':   0.22813,
    'HFC-4310mee': 0.35731,
    'NF3':          0.20448,
    'C2F6':         0.26105,
    'C3F8':         0.26999,
    'C4F10':      0.36874,
    'C5F12':      0.4076,
    'C6F14':      0.44888,
    'C6F14':      0.44888,
    'C7F16':        0.50312,
    'C8F18':        0.55787,
    'CF4':          0.09859,
    'c-C4F8':       0.31392,
    'SF6':          0.56657,
    'SO2F2':        0.21074,
    'CCl4':         0.16616,
    'CFC-11':       0.25941,
    'CFC-112':      0.28192,
    'CFC-112a':     0.24564,
    'CFC-113':      0.30142,
    'CFC-113a':     0.24094, 
    'CFC-114':      0.31433,
    'CFC-114a':     0.29747,
    'CFC-115':      0.24625,
    'CFC-12':       0.31998,
    'CFC-13':       0.27752,
    'CH2Cl2':       0.02882,
    'CH3Br':        0.00432,
    'CH3CCl3':      0.06454,
    'CH3Cl':        0.00466,
    'CHCl3':        0.07357,
    'HCFC-124':     0.20721,
    'HCFC-133a':    0.14995,
    'HCFC-141b':    0.16065,
    'HCFC-142b':    0.19329,
    'HCFC-22':      0.21385,
    'HCFC-31':      0.068,
    'Halon-1202':   0,       # not in dataset
    'Halon-1211':   0.30014,
    'Halon-1301':   0.29943,
    'Halon-2402':   0.31169,
    'CO2':          0,       # different relationship
    'CH4':          0,       # different relationship
    'N2O':          0        # different relationship
}

# back calculate emissions
lifetime = 14
decay_rate = 1 / lifetime
decay_factor = np.exp(-decay_rate)

mass_atmosphere = 5.1352e18 # kg
molecular_weight_air = 28.97 # g/mol
molecular_weight_hfc134a = 102.03 # g/mol

concentration_per_emission = 1 / (
    mass_atmosphere / 1e18 * molecular_weight_hfc134a / molecular_weight_air
)

def process_df(df_in, years):
    ems_long = df_in.melt(
        id_vars='Variable',
        value_vars=years,
        var_name='Year',
        value_name='Value'
    )
    
    ems_long['Year'] = ems_long['Year'].astype(int)
    
    ems_out = (
        ems_long
        .pivot(index='Year', columns='Variable', values='Value')
        .sort_index()
    )
    return ems_out

spec_remove = ['Halon-1202', 'NOx aviation']

scen_specific_specs_to_remove = {
    # 'hist-GHG':['Solar', 'Volcanic'],
    # 'hist-aer':['Solar', 'Volcanic', 'CH2Cl2', 'CHCl3', 'HFC-152a',
    #             'HFC-236fa', 'HFC-365mfc', 'NF3', 'C3F8', 'C4F10', 'C5F12',
    #             'C7F16', 'C8F18', 'c-C4F8', 'SO2F2'],
    # 'hist-CO2':['Solar', 'Volcanic', 'CH2Cl2', 'CHCl3', 'HFC-152a',
    #             'HFC-236fa', 'HFC-365mfc', 'NF3', 'C3F8', 'C4F10', 'C5F12',
    #             'C7F16', 'C8F18', 'c-C4F8', 'SO2F2'],
    # 'esm-allGHG-ssp370-lowNTCF':['Solar', 'Volcanic'],
    # 'esm-allGHG-ssp370-lowCH4':['Solar', 'Volcanic'],
    # 'esm-allGHG-ssp370-lowNTCF-HighCH4':['Solar', 'Volcanic'],
    "VL-CF":['Solar', 'Volcanic'],
    "VL-CTAP":['Solar', 'Volcanic'],
    "ML-CTAP":['Solar', 'Volcanic'], 
    "HL-CTAP":['Solar', 'Volcanic'], 
    "VL-CF-CTAP":['Solar', 'Volcanic'], 
    "ssp2com":['Solar', 'Volcanic'],   
    "ssp2com-cmip7": ['Solar', 'Volcanic'],
    }

for scen in scens:
    print(scen)
        
    f = FAIR()
    f.define_time(start_year, end_year, 1)
    
    f.define_scenarios([scen])
    configs = ['test']
    f.define_configs(configs)
    
    species, properties = read_properties()
    
    species = [s for s in species if s not in spec_remove]
    if scen in scen_specific_specs_to_remove.keys():
        species = [s for s in species if s not in scen_specific_specs_to_remove[scen]]
    
    for s in spec_remove:
        properties.pop(s, None)
    
    f.define_species(species, properties)
    
    f.allocate()
    f.fill_species_configs()
    
    f.fill_from_rcmip(
                emissions_file=patched_emissions_file,
                concentration_file=patched_concentration_file,
                forcing_file=forcing_file,
    )
        
    
    initialise(f.concentration, f.species_configs['baseline_concentration'])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    
    capacities = [4.22335014, 16.5073541, 86.1841127]
    kappas = [1.31180598, 2.61194068, 0.92986733]
    epsilon = 1.29020599
    fill(f.climate_configs['ocean_heat_capacity'], capacities)
    fill(f.climate_configs['ocean_heat_transfer'], kappas)
    fill(f.climate_configs['deep_ocean_efficacy'], epsilon)
    
    f.run()
    
    
    # get Montreal gas effect on EESC concentration and direct ERF
    
    eesc = (
        f.concentration
        .sel(
            config="test",
            specie="Equivalent effective stratospheric chlorine"
        )
    )
    
    species_list = f.species_configs.sel(config="test").specie.where(
        (f.species_configs.sel(config="test").cl_atoms > 0) |
        (f.species_configs.sel(config="test").br_atoms > 0),
        drop=True
    ).values.tolist()
    
    montreal_erf = f.forcing.sel(config="test", specie=species_list).sum(dim="specie")
    
    
    
    # process the other emissions and combine into csvs
    
    
    ems_species = {
        'Emissions|CH4': 'Emissions.Total CH4 Emissions',
        'Emissions|CO': 'Emissions.CO Emissions',
        'Emissions|CO2|Energy and Industrial Processes': 'Emissions.CO2 Emissions from Fossil use',
        'Emissions|N2O': 'Emissions.Total N2O Emissions',
        'Emissions|NOx': 'Emissions.Total NOx Emissions',
        'Emissions|Sulfur': 'Emissions.Total SO2 Emissions',
        'Emissions|VOC': 'Emissions.VOC Emissions',
    }
    
    
    
    df_ssp = pd.DataFrame()
    df_ssp['Year'] = np.arange(start_year, end_year+1)
    df_ssp = df_ssp.set_index('Year')
    
    # hfcs        
    hfc134a_eq = np.zeros(n_years)
    for gas in f_gases:
        hfc134a_eq = hfc134a_eq + f.concentration[:,f.scenarios.index(scen),
                  0,f.species.index(gas)] * radeff[gas] / radeff['HFC-134a']
        
    hfc134a_eq_minus_baseline = hfc134a_eq.values - hfc134a_eq.values[0]
    
    new_ems = np.zeros(n_years)
    for i in range(1, n_years):
        new_ems[i] = (hfc134a_eq_minus_baseline[i] - hfc134a_eq_minus_baseline[i-1
                           ]*decay_factor)/concentration_per_emission
      
    df_ssp['Emissions.HFC134a eq Emissions'] = new_ems
    
    # Montreal
    df_ssp['Ozone Forcing.Montreal gases equivalent effective stratospheric chlorine'
           ] = eesc.sel(scenario=scen).values
    df_ssp['Minor GHGs Forcing.Montreal Gases Effective Radiative Forcing'
           ] = montreal_erf.sel(scenario=scen).values
        
    # Others
    
    ems_filtered = data_in[
        (data_in['Scenario'] == scen) &
        (data_in['Region'] == 'World') &
        (data_in['Variable'].isin(ems_species.keys()))
    ]
        

    year_cols = [c for c in ems_filtered.columns if c.isdigit()]
    
    ems_df = process_df(ems_filtered, year_cols)
    
    df_ssp = df_ssp.join(ems_df)
    df_ssp = df_ssp.rename(columns=ems_species)


    # output full ems-driven
    
    if scen in allghg_scens:
        df_ssp.to_csv(f'{outdir}/esm-allGHG-{scen}.csv')
    
    # ssp2com only has allGHG
    if scen == 'ssp2com':
        continue
    
    # make with non-CO2 conc (ie CH4, N2O) for esm-ssp (except the CH4 variants which are only allGHG)
    df_ssp_nonCO2_conc = copy.deepcopy(df_ssp)
    
    df_ssp_nonCO2_conc = df_ssp_nonCO2_conc.drop(columns=[
        'Emissions.Total CH4 Emissions',
        'Emissions.Total N2O Emissions',
        ])
    df_n2o = conc_in[
        (conc_in['Scenario'] == scen) &
        (conc_in['Region'] == 'World') &
        (conc_in['Variable'] == 'Atmospheric Concentrations|N2O')
    ]
    df_ssp_nonCO2_conc['N2O Forcing.Atmos N2O exogenous'] = process_df(df_n2o, year_cols)
    
    df_ch4 = conc_in[
        (conc_in['Scenario'] == scen) &
        (conc_in['Region'] == 'World') &
        (conc_in['Variable'] == 'Atmospheric Concentrations|CH4')
    ]
    df_ssp_nonCO2_conc['CH4 Forcing.Atmos CH4 exogenous'] = process_df(df_ch4, year_cols)
    
    if scen in esm_scens:
        df_ssp_nonCO2_conc.to_csv(f'{outdir}/esm-{scen}.csv')
        
    # and make with CO2, CH4, N2O conc for ssp ie conc-driven
    # but only for conc driven
    
    if scen not in conc_driven_scens:
        continue

    df_ssp_ghg_conc = copy.deepcopy(df_ssp_nonCO2_conc)
    
    df_ssp_ghg_conc = df_ssp_ghg_conc.drop(columns=[
        'Emissions.CO2 Emissions from Fossil use',
        ])
    
    df_co2 = conc_in[
        (conc_in['Scenario'] == scen) &
        (conc_in['Region'] == 'World') &
        (conc_in['Variable'] == 'Atmospheric Concentrations|CO2')
    ]
    
    df_ssp_ghg_conc['CO2 Forcing.Atmos CO2 exogenous'] = process_df(df_co2, year_cols)
        
    df_ssp_ghg_conc.to_csv(f'{outdir}/{scen}.csv')
        
