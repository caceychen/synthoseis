from collections import defaultdict
import datetime
import json
import os
import tempfile
import pathlib
import glob
import shutil
import sqlite3
from subprocess import CalledProcessError
import numpy as np
from numpy.random import SeedSequence, default_rng
import zarr
import zarr.storage
import subprocess

from datagenerator._fsutil import chmod_recursive
dir_name = os.path.dirname(__file__)
CONFIG_PATH = os.path.abspath(os.path.join(dir_name, "../config/config_ht.json"))


#: Config switches that restore pre-30-Dec-2026 behaviour (see docs/new-baseline-validation.md).
LEGACY_PHYSICS_FLAGS = (
    "legacy_partial_voxel_lithology",  # first partial-voxel contribution counted twice
    "legacy_histogram_normalization",  # "normalized" volumes histogram-equalised (not amplitude preserving)
    "legacy_water_shear",  # seawater Vs = 1000 m/s instead of 0
    "legacy_postcritical_real_part",  # keep only the real part of post-critical reflection coefficients
    "legacy_depth_as_time",  # depth samples used as time samples (no depth-to-time conversion)
    "legacy_augmentation_seabed",  # augmentation seabed divided by digi a second time (4x too shallow)
)


def validate_fault_count_config(min_faults, max_faults) -> None:
    """Validate ``min_number_faults``/``max_number_faults`` for opt-in use.

    Only applied when ``fault_count_from_config`` is true; the legacy path
    keeps its historic (unvalidated) behaviour so default runs are unchanged.

    Raises
    ------
    ValueError
        If either value is not an integer, ``min_faults < 1``,
        ``max_faults < 2`` (the ``stair_case`` and ``horst_and_graben`` fault
        modes need at least two faults; rejecting it here makes the failure
        independent of which mode the seed draws) or ``min_faults > max_faults``.
    """
    for name, value in (
        ("min_number_faults", min_faults),
        ("max_number_faults", max_faults),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(
                f"{name} must be an integer when fault_count_from_config is true, "
                f"got {value!r}"
            )
    if min_faults < 1:
        raise ValueError(
            "min_number_faults must be >= 1 when fault_count_from_config is true, "
            f"got {min_faults}"
        )
    if max_faults < 2:
        raise ValueError(
            "max_number_faults must be >= 2 when fault_count_from_config is true "
            "(the stair_case and horst_and_graben fault modes need at least 2 "
            f"faults), got {max_faults}"
        )
    if min_faults > max_faults:
        raise ValueError(
            "min_number_faults must be <= max_number_faults when "
            f"fault_count_from_config is true, got min_number_faults={min_faults} "
            f"and max_number_faults={max_faults}"
        )


class Parameters:
    """
    Parameter object storing all model parameters.

    Attributes
    ----------
    model_dir_name : str
        This is the name that the directory will be given, by default `seismic`
    parameter_file : str
        User parameters are read from the 'user_config' json file, and
        additional model parameters are set.
    test_mode : int
        If test_mode is set using an integer, the size of the model will
        be reduced e.g 100 makes a 100x100.It reduces the ammount of
        time that the program takes to generate data usueful when testing
        a model.

        **Warning: If you put too small a number, the model may fail due to
        not enough space to place faults etc...**

        Value should ideally be >= 50
    runid : str
        The string runid will be added to the final model directory.
    rpm_scaling_factors : dict
        These are user-defined parameter. You can use the defaults
        provided, but results might be unrealistic.
        These might need to be tuned to get reaslistic synthetic
        data.
    sqldict : dict
        This is a dictionary structure that stores all the parameters
        of the model. This dictionary eventually gets written to a
        sqlite DB file.

    Methods
    -------
    setup_model(rpm_factors=None) -> None:
        Method to set up all the necesary parameters to start a new model.
    make_directories() -> None:
        Method that generates all necessary directory structures on disk
    write_key_file():
        Method to generate a key file that describes coordinate systems,
        track, bin, digi (inline, xlines, )
    write_to_logfile(msg, mainkey=None, subkey=None, val=""):
        Method that writes to the logfile
    """

    def __init__(self, user_config: str = CONFIG_PATH, test_mode=None, runid=None):
        """
        Initialize the Parameters object.

        Parameters
        ----------
        user_config : `str`, optional
            This is the path on disk that points to a `.json` file
            that contains the configurations for each run, by default CONFIG_PATH
        test_mode : `int`, optional
            The parameter that sets the running mode, by default 0
        runid : `str`, optional
            This is the runid of the run, this comes in handy when you have many runs
            with various permutations of parameters, by default None
        """
        self.model_dir_name: str = "seismic"
        self.parameter_file = user_config
        self.test_mode = test_mode
        self.runid = runid
        self.rpm_scaling_factors = dict()
        self.sqldict = defaultdict(dict)

    def __repr__(self):
        """
        Representation method

        Parameters
        ----------
        self : `Parameters`
            The instance of the Parameters object
        """
        # Make nice repr instead of a print method
        items = ("\t{} = {}".format(k, v) for k, v in self.__dict__.items())
        return "{}:\n{}".format(self.__class__.__name__, "\n".join(sorted(items)))

    def __getitem__(self, key: str):
        """__getitem__

        Enable retrieval of values as though the class instance is a dict

        Parameters
        ----------
        key : str
            The key desired to be accessed

        Returns
        -------
        any
            Value of the key
        """
        return self._shared_state[key]

    def setup_model(self, rpm_factors=None, seed=None) -> None:
        """
        Setup Model
        -----------
        Sets up the creation of essential parameters and directories

        Parameters
        ----------
        rpm_factors : `dict`, optional
            The rock physics model factors for generating the synthetic cube.
            By default the rpm factors come from a default in the main.py file

        Returns
        -------
        None
        """
        # Set up SeedSequence for reproducible randomness
        if seed is not None:
            self.master_ss = SeedSequence(seed)
        elif self.test_mode is not None:
            self.master_ss = SeedSequence(self.test_mode)
        else:
            self.master_ss = SeedSequence()
        self.effective_seed = self.master_ss.entropy
        (
            self.param_ss,
            self.horizon_ss,
            self.fault_ss,
            self.noise_ss,
            self.property_ss,
            self.augment_ss,
            self.ava_ss,
        ) = self.master_ss.spawn(7)
        self.rng = default_rng(self.param_ss)

        # Set model parameters
        self._set_model_parameters(self.model_dir_name)
        self.make_directories()
        self.write_key_file()
        self._setup_rpm_scaling_factors(rpm_factors)

        # Write model parameters to logfile
        self._write_initial_model_parameters_to_logfile()

    def make_directories(self) -> None:
        """
        Make directories.
        -----------------

        Creates the necessary directories to run the model.

        This function creates the directories on disk
        necessary for the model to run.

        Parameters
        ----------
        self : `Parameters`

        Returns
        -------
        None
        """
        print(f"\nModel folder: {self.work_subfolder}")
        self.sqldict["model_id"] = pathlib.Path(self.work_subfolder).name
        for folder in [self.project_folder, self.work_subfolder, self.temp_folder]:
            try:
                os.stat(folder)
            except OSError:
                print(f"Creating directory: {folder}")
                # Try making folders (can fail if multiple models are being built simultaneously in a new dir)
                try:
                    os.mkdir(folder)
                except OSError:
                    pass
        failed = chmod_recursive(self.work_subfolder)
        if failed:
            print(f"Could not chmod {self.work_subfolder}. Continuing...")

    def write_key_file(self) -> None:
        """
        Write key file
        --------------

        Writes a file that ocntains important parameters about the cube.

        Method that writes important parameters about the synthetic cube
        such as coordinate transforms and sizes.

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        # Set plausible key file values
        geom_expand = dict()
        geom_expand["3D_NAME"] = "synthetic data for training"
        geom_expand["COORD_METHOD"] = 1
        geom_expand["DATA_TYPE"] = "3D"
        geom_expand["DELTA_BIN_NUM"] = 1
        geom_expand["DELTA_TRACK_NUM"] = 1
        geom_expand["DIGITIZATION"] = 4
        geom_expand["EPSG_CRS"] = 32066
        geom_expand["FIRST_BIN"] = 1000
        geom_expand["FIRST_TRACK"] = 2000
        geom_expand["FORMAT"] = 1
        geom_expand["N_BIN"] = self.cube_shape[1]
        geom_expand["N_SAMP"] = self.cube_shape[2]
        geom_expand["N_TRACK"] = self.cube_shape[0]
        geom_expand["PROJECTION"] = 316
        geom_expand["REAL_DELTA_X"] = 100.0
        geom_expand["REAL_DELTA_Y"] = 100.0
        geom_expand["REAL_GEO_X"] = 1250000.0
        geom_expand["REAL_GEO_Y"] = 10500000.0
        geom_expand["SKEW_ANGLE"] = 0.0
        geom_expand["SUBPOINT_CODE"] = "TTTBBB"
        geom_expand["TIME_OR_DEPTH"] = "TIME"
        geom_expand["TRACK_DIR"] = "H"
        geom_expand["XFORM_TO_WGS84"] = 1241
        geom_expand["ZERO_TIME"] = 0

        # Write the keyfile
        outputkey = os.path.join(
            self.work_subfolder, "seismicCube_" + self.date_stamp + ".key"
        )
        with open(outputkey, "w") as key:
            key.write(
                "{}MESSAGE_FILE\n".format(20 * " ")
            )  # spaces are important here.. Require 20 of them
            key.write("3D_NAME C %s\n" % geom_expand["3D_NAME"])
            key.write("COORD_METHOD I %d\n" % int(geom_expand["COORD_METHOD"]))
            key.write("DATA_TYPE C %s\n" % geom_expand["DATA_TYPE"])
            key.write("DELTA_BIN_NUM I %d\n" % int(geom_expand["DELTA_BIN_NUM"]))
            key.write("DELTA_TRACK_NUM I %d\n" % int(geom_expand["DELTA_TRACK_NUM"]))
            key.write("DIGITIZATION I %d\n" % int(geom_expand["DIGITIZATION"]))
            key.write("EPSG_CRS I %d\n" % int(geom_expand["EPSG_CRS"]))
            key.write("FIRST_BIN I %d\n" % int(geom_expand["FIRST_BIN"]))
            key.write("FIRST_TRACK I %d\n" % int(geom_expand["FIRST_TRACK"]))
            key.write("FORMAT I %d\n" % int(geom_expand["FORMAT"]))
            key.write("N_BIN I %d\n" % int(geom_expand["N_BIN"]))
            key.write("N_SAMP I %d\n" % int(geom_expand["N_SAMP"]))
            key.write("N_TRACK I %d\n" % int(geom_expand["N_TRACK"]))
            key.write("PROJECTION I %d\n" % int(geom_expand["PROJECTION"]))
            key.write("REAL_DELTA_X R %f\n" % float(geom_expand["REAL_DELTA_X"]))
            key.write("REAL_DELTA_Y R %f\n" % float(geom_expand["REAL_DELTA_Y"]))
            key.write("REAL_GEO_X R %f\n" % float(geom_expand["REAL_GEO_X"]))
            key.write("REAL_GEO_Y R %f\n" % float(geom_expand["REAL_GEO_Y"]))
            key.write("SKEW_ANGLE R %f\n" % float(geom_expand["SKEW_ANGLE"]))
            key.write("SUBPOINT_CODE C %s\n" % geom_expand["SUBPOINT_CODE"])
            key.write("TIME_OR_DEPTH C %s\n" % geom_expand["TIME_OR_DEPTH"])
            key.write("TRACK_DIR C %s\n" % geom_expand["TRACK_DIR"])
            key.write("XFORM_TO_WGS84 I %d\n" % int(geom_expand["XFORM_TO_WGS84"]))
            key.write("ZERO_TIME I %d\n" % int(geom_expand["ZERO_TIME"]))
        print(f"\nKeyfile created at {outputkey}")

    def write_to_logfile(self, msg, mainkey=None, subkey=None, val="") -> None:
        """
        write_to_logfile

        Method to write msg to model_parameter file
        (includes newline)

        Parameters
        ----------
        msg : `string`
        Required string object that will be written tom model parameter file.
        mainkey : `string`
        String of the key to be written into de sql dictionary.
        subkey : `string`
        String of the subkey to be written into de sql dictionary.
        val : `string`
        String of the value that should be written into the sql dictionary.

        Returns
        -------
        None
        """
        if msg is not None:
            with open(self.logfile, "a") as f:
                f.write(f"{msg}\n")
        if mainkey is not None:
            self.sqldict[mainkey][subkey] = val
            # for k, v in self.sqldict.items():
            #     print(f"{k}: {v}")

    def write_sqldict_to_logfile(self, logfile=None) -> None:
        """
        write_sqldict_to_logfile

        Write the sql dictionary to the logfile

        Parameters
        ----------
        logfile : `string`
        The path to the log file. By default None

        Returns
        -------
        None
        """
        if logfile is None:
            logfile = self.logfile
        with open(logfile, "a") as f:
            for k, nested in self.sqldict.items():
                print(k, file=f)
                if k == "model_id":
                    print(f"\t{nested}", file=f)
                else:
                    for subkey, value in nested.items():
                        print(f"\t{subkey}: {value}", file=f)
                print(file=f)

    def write_sqldict_to_db(self) -> None:
        """
        write_sqldict_to_db

        Method to write the sqldict to database sqlite file

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        model_id = pathlib.Path(self.work_subfolder).name
        model_parameters = self.sqldict["model_parameters"]
        fault_keys = [k for k in self.sqldict.keys() if "fault" in k]
        closure_keys = [k for k in self.sqldict.keys() if "closure" in k]

        conn = sqlite3.connect(os.path.join(self.work_subfolder, "parameters.db"))
        # tables = ["model_parameters", "fault_parameters", "closure_parameters"]
        # create tables
        sql = f"CREATE TABLE model_parameters (model_id string primary key, {','.join(model_parameters.keys())})"
        conn.execute(sql)
        # insert model_parameters
        columns = "model_id, " + ", ".join(model_parameters.keys())
        placeholders = ", ".join("?" * (len(model_parameters) + 1))
        sql = f"INSERT INTO model_parameters ({columns}) VALUES ({placeholders})"
        values = tuple([model_id] + [str(x) for x in model_parameters.values()])
        conn.execute(sql, values)
        conn.commit()

        # fault parameters
        if len(fault_keys) > 0:
            f = tuple(self.sqldict[fault_keys[0]].keys())
            sql = f"CREATE TABLE fault_parameters ({','.join(f)})"
            conn.execute(sql)
            columns = ", ".join(self.sqldict[fault_keys[0]].keys())
            placeholders = ", ".join("?" * len(self.sqldict[fault_keys[0]].keys()))
            for f in fault_keys:
                sql = (
                    f"INSERT INTO fault_parameters ({columns}) VALUES ({placeholders})"
                )
                conn.execute(sql, tuple(self.sqldict[f].values()))
                conn.commit()

        if len(closure_keys) > 0:
            c = tuple(self.sqldict[closure_keys[0]].keys())
            sql = f"CREATE TABLE closure_parameters ({','.join(c)})"
            conn.execute(sql)
            columns = ", ".join(self.sqldict[closure_keys[0]].keys())
            placeholders = ", ".join("?" * len(self.sqldict[closure_keys[0]].keys()))
            for c in closure_keys:
                sql = f"INSERT INTO closure_parameters ({columns}) VALUES ({placeholders})"
                conn.execute(sql, tuple(self.sqldict[c].values()))
                conn.commit()

    def _setup_rpm_scaling_factors(self, rpm_factors: dict) -> None:
        """
        Setup Rock Physics Model scaling factors
        ----------------------------------------

        Method to initialize all the rock physics model
        scaling factors. Method also writes the values to
        the model_parameters log file.

        Parameters
        ----------
        TODO remove the default in the main.py or have a single source of truth
        rpm_factors : `dict`
        Dictionary containing the scaling factors for the RPM.
        If no RPM factors are provided, the default values are used.

        Returns
        -------
        None
        """
        if rpm_factors and not self.test_mode:
            self.rpm_scaling_factors = rpm_factors
        else:
            # Use defaults for RPM Z-shifts and scaling factors
            self.rpm_scaling_factors = dict()
            self.rpm_scaling_factors["layershiftsamples"] = int(
                self.rng.triangular(35, 75, 125)
            )
            self.rpm_scaling_factors["RPshiftsamples"] = int(
                self.rng.triangular(5, 11, 20)
            )
            self.rpm_scaling_factors["shalerho_factor"] = 1.0
            self.rpm_scaling_factors["shalevp_factor"] = 1.0
            self.rpm_scaling_factors["shalevs_factor"] = 1.0
            self.rpm_scaling_factors["sandrho_factor"] = 1.0
            self.rpm_scaling_factors["sandvp_factor"] = 1.0
            self.rpm_scaling_factors["sandvs_factor"] = 1.0
            self.rpm_scaling_factors["nearfactor"] = 1.0
            self.rpm_scaling_factors["midfactor"] = 1.0
            self.rpm_scaling_factors["farfactor"] = 1.0
        # Write factors to logfile
        for k, v in self.rpm_scaling_factors.items():
            self.write_to_logfile(
                msg=f"{k}: {v}", mainkey="model_parameters", subkey=k, val=v
            )

    def _set_model_parameters(self, dname: str) -> None:
        """
        Set Model Parameters
        ----------------------------------------

        Method that sets model parameters from user-provided
        config.json file

        Parameters
        ----------
        dname : `str`
        Directory name specified in the configuration file,
        or the default is used

        Returns
        -------
        None
        """
        self.current_dir = os.getcwd()
        self.start_time = datetime.datetime.now()
        self.date_stamp = self.year_plus_fraction()

        # Read from input json
        self.parameters_json = self._read_json()
        self._read_user_params()
        if self.seed_global_numpy_rng:
            # generate_state() does not advance the SeedSequence spawn counter,
            # so the spawned child streams are identical with the flag on or off.
            np.random.seed(int(self.master_ss.generate_state(1)[0]))

        # Directories
        model_dir = f"{dname}__{self.date_stamp}"
        temp_dir = f"temp_folder__{self.date_stamp}"
        self.work_subfolder = os.path.abspath(
            os.path.join(self.project_folder, model_dir)
        )
        self.temp_folder = os.path.abspath(
            os.path.join(self.work_folder, f"temp_folder__{self.date_stamp}")
        )
        if self.runid:
            self.work_subfolder = f"{self.work_subfolder}_{self.runid}"
            self.temp_folder = f"{self.temp_folder}_{self.runid}"

        # Various model parameters, not in config
        self.num_lyr_lut = self.cube_shape[2] * 2 * self.infill_factor
        # 2500 voxels = 25x25x4m voxels size, 25% porosity and closures > ~40,000 bbl
        # Use the minimum voxel count as initial closure size filter
        self.closure_min_voxels = min(
            self.closure_min_voxels_simple,
            self.closure_min_voxels_faulted,
            self.closure_min_voxels_onlap,
        )
        self.order = self.bandwidth_ord

        if self.test_mode:
            self._set_test_mode(self.test_mode, self.test_mode)

        # Random choices are separated into this method
        self._randomly_chosen_model_parameters()
        # Fault choices
        self._fault_settings()

        # Logfile
        self.logfile = os.path.join(
            self.work_subfolder, f"model_parameters_{self.date_stamp}.txt"
        )

    def _calculate_snr_after_lateral_filter(self, sn_db: float) -> float:
        """
        Calculate Signal:Noise Ratio after lateral filter
        ----------------------------------------

        Method that computes the signal to noise ratio after
        the lateral filter is applied.

        Parameters
        ----------
        sn_db : `float`
            Value of the signal to noise value from the database

        Returns
        -------
        pre_smear_snr : `float`
            Signal to noise ratio after the lateral filter is applied
        """
        snr_of_lateral_filter = 10 * np.log10(self.lateral_filter_size**2)
        pre_smear_snr = sn_db - snr_of_lateral_filter
        return pre_smear_snr

    def _randomly_chosen_model_parameters(self) -> None:
        """
        Randomly Chosen Model Parameters
        ----------------------------------------

        Method that sets all randomly chosen model parameters

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # Initial layer standard deviation
        self.initial_layer_stdev = (
            self.rng.uniform(self.lyr_stdev[0], high=self.lyr_stdev[1])
            * self.infill_factor
        )

        # lateral filter size, either 1x1, 3x3 or 5x5
        self.lateral_filter_size = int(self.rng.uniform(0, 2) + 0.5) * 2 + 1

        # Signal to noise in decibels — use self.rng for reproducibility
        left, mode, right = self.snr_db[0], self.snr_db[1], self.snr_db[2]
        sn_db = left - 1  # ensure we enter the loop
        while sn_db < left or sn_db > right:
            sn_db = self.rng.triangular(left - (mode - left), mode, right + (right - mode))
        self.sn_db = sn_db

        # Percentage of layers that are sand
        self.sand_layer_pct = self.rng.uniform(
            low=self.sand_layer_pct_min, high=self.sand_layer_pct_max
        )

        # Minimum shallowest depth of seabed
        if (
            len(self.seabed_min_depth) > 1
        ):  # if low/high value provided, select a value between these
            self.seabed_min_depth = self.rng.integers(
                low=self.seabed_min_depth[0], high=self.seabed_min_depth[1]
            )

        # Low/High bandwidth to be used
        self.lowfreq = self.rng.uniform(self.bandwidth_low[0], self.bandwidth_low[1])
        self.highfreq = self.rng.uniform(
            self.bandwidth_high[0], self.bandwidth_high[1]
        )

        # Choose whether to add coherent noise
        self.add_noise = self.rng.choice((0, 1))
        if self.add_noise == 1:
            self.smiley_or_frowny = self.rng.choice((0, 1))
            if self.smiley_or_frowny == 1:
                self.fnoise = "random_coherent_frowns"
                print("Coherent frowns will be inserted")
            else:
                self.fnoise = "random_coherent_smiles"
                print("Coherent smiles will be inserted")
        else:
            self.fnoise = "random"
            print("No coherent noise will be inserted")

        # Salt inclusion
        self.noise_stretch_factor = self.rng.uniform(1.15, 1.35)
        if self.include_salt:
            print(
                "Salt will be inserted. noise_stretch_factor = {}".format(
                    np.around(self.noise_stretch_factor, 2)
                )
            )
        else:
            print("Salt will be NOT be inserted.")

    def _read_json(self) -> dict:
        # TODO Move this to a separate function in utlis?
        """
        Read JSON file
        ----------------------------------------

        Reads a json file on disk and loads it as
        dictionary

        Parameters
        ----------
        None

        Returns
        -------
        config : `dict`
            Dictionary with the configuration options
        """
        with open(self.parameter_file) as f:
            config: dict = json.load(f)
        return config

    def _read_user_params(self) -> None:
        """
        Read User Params
        ----------------------------------------

        Takes the read in dictionary of JSON configuration
        and reads each parameter and inserts it into the
        attributes.

        In the end it prints a summary of the parameters
        to the console.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        d = self._read_json()
        self.project = d["project"]
        self.project_folder = os.path.expanduser(d["project_folder"])
        wfolder = os.path.expanduser(d["work_folder"])
        if not os.path.exists(wfolder):
            # Missing work_folder: use the system temp folder (honours TMPDIR, e.g. a scratch disk).
            wfolder = tempfile.gettempdir()
        self.work_folder = wfolder
        # read parameters into Parameter class attributes
        self.cube_shape = tuple(d["cube_shape"])
        self.incident_angles = tuple(d["incident_angles"])
        self.digi = d["digi"]
        self.infill_factor = d["infill_factor"]
        self.lyr_stdev = d["initial_layer_stdev"]
        self.thickness_min = d["thickness_min"]
        self.thickness_max = d["thickness_max"]
        self.seabed_min_depth = d["seabed_min_depth"]
        self.snr_db = d["signal_to_noise_ratio_db"]
        # self.random_depth_perturb = d['random_depth_perturb_range']
        self.bandwidth_low = d["bandwidth_low"]
        self.bandwidth_high = d["bandwidth_high"]
        self.bandwidth_ord = d["bandwidth_ord"]
        self.dip_factor_max = d["dip_factor_max"]
        self.min_number_faults = d["min_number_faults"]
        self.max_number_faults = d["max_number_faults"]
        # Opt-in (default off): draw every fault mode's fault count from
        # [min_number_faults, max_number_faults] instead of the legacy hard-coded
        # ranges. Changes RNG draws, so it must stay off to reproduce legacy output.
        self.fault_count_from_config = d.get("fault_count_from_config", False)
        if not isinstance(self.fault_count_from_config, bool):
            raise ValueError(
                "fault_count_from_config must be true or false, "
                f"got {self.fault_count_from_config!r}"
            )
        if self.fault_count_from_config:
            validate_fault_count_config(
                self.min_number_faults, self.max_number_faults
            )
        self.basin_floor_fans = d["basin_floor_fans"]
        self.pad_samples = d["pad_samples"]
        self.qc_plots = d["extra_qc_plots"]
        self.verbose = d["verbose"]
        self.include_channels = d["include_channels"]
        self.include_salt = d["include_salt"]
        self.max_column_height = d["max_column_height"]
        self.closure_types = d["closure_types"]
        self.closure_min_voxels_simple = d["min_closure_voxels_simple"]
        self.closure_min_voxels_faulted = d["min_closure_voxels_faulted"]
        self.closure_min_voxels_onlap = d["min_closure_voxels_onlap"]
        self.partial_voxels = d["partial_voxels"]
        self.variable_shale_ng = d["variable_shale_ng"]
        self.sand_layer_thickness = d["sand_layer_thickness"]
        self.sand_layer_pct_min = d["sand_layer_fraction"]["min"]
        self.sand_layer_pct_max = d["sand_layer_fraction"]["max"]
        self.broadband_qc_volume = d["broadband_qc_volume"]
        self.model_qc_volumes = d["model_qc_volumes"]
        self.model_store_in_memory = bool(d.get("model_store_in_memory", False))
        self.cleanup_intermediates = bool(d.get("cleanup_intermediates", True))
        # Opt-in (default off): seed NumPy's *global* RNG from the master
        # SeedSequence so the code paths that still use np.random (histogram
        # normalisation, augmentation, simplex noise) become reproducible for a
        # given seed. Off by default so default behaviour is unchanged.
        self.seed_global_numpy_rng = d.get("seed_global_numpy_rng", False)
        if not isinstance(self.seed_global_numpy_rng, bool):
            raise ValueError(
                "seed_global_numpy_rng must be true or false, "
                f"got {self.seed_global_numpy_rng!r}"
            )
        # Opt-in (default off): also write measured AVA class labels, Shuey
        # intercept/gradient and closure-derived AVA semantics to <run>/ava/.
        # Pure post-processing of existing volumes: draws no random numbers.
        self.ava_labels = d.get("ava_labels", False)
        if not isinstance(self.ava_labels, bool):
            raise ValueError(
                f"ava_labels must be true or false, got {self.ava_labels!r}"
            )
        # Zoeppritz form of the seismic kernel: "exact" (default, Aki &
        # Richards 1980, = the Rust default) or "legacy" (the historical
        # expression with the det typo, as in runs before this change), see
        # docs/zoeppritz-fix.md.
        from datagenerator.ava import ZOEPPRITZ_FORMS

        self.zoeppritz_form = d.get("zoeppritz_form", "exact")
        if self.zoeppritz_form not in ZOEPPRITZ_FORMS:
            raise ValueError(
                f"zoeppritz_form must be one of {ZOEPPRITZ_FORMS}, got {self.zoeppritz_form!r}"
            )
        # Noise of each angle stack mixes two noise fields with cos^2 / sin^2 of the
        # angle in radians. True reproduces runs made before the fix, which used the
        # angle in degrees (same as the Rust legacy_angle_weights option).
        self.legacy_noise_angle_weights = d.get("legacy_noise_angle_weights", False)
        if not isinstance(self.legacy_noise_angle_weights, bool):
            raise ValueError(
                "legacy_noise_angle_weights must be true or false, "
                f"got {self.legacy_noise_angle_weights!r}"
            )
        # The noise level is set from the reflectivity below the seabed. True
        # reproduces runs made before the fix, which measured from about a fifth of
        # the seabed depth: that included the strong seabed reflection, so the noise
        # was too strong (S/N 1.2-3.6 dB below the configured value in the models tested).
        self.legacy_noise_seabed = d.get("legacy_noise_seabed", False)
        if not isinstance(self.legacy_noise_seabed, bool):
            raise ValueError(f"legacy_noise_seabed must be true or false, got {self.legacy_noise_seabed!r}")
        # Physics fixes of 30 Dec 2026; each True reproduces runs made before it.
        for flag in LEGACY_PHYSICS_FLAGS:
            value = d.get(flag, False)
            if not isinstance(value, bool):
                raise ValueError(f"{flag} must be true or false, got {value!r}")
            setattr(self, flag, value)
        # Opt-in (default off): pre-stack angle gathers written to
        # seismic/angle_gather_<stamp>.zarr. Draws no random numbers.
        from datagenerator.angle_gathers import parse_angle_gathers

        self.angle_gathers = parse_angle_gathers(d.get("angle_gathers"))
        # Opt-in (default off): AVA target control. Each oil/gas closure draws
        # a target class from ava_control.class_distribution and a recipe from
        # datagenerator.ava.AVA_V0_RECIPES that overrides its rock properties.
        # Needs an RPM with the recipe interface (e.g. project "physical").
        from datagenerator.ava import normalise_ava_control_config

        raw_ava_control = d.get("ava_control") or {}
        if not isinstance(raw_ava_control, dict):
            raise ValueError(f"ava_control must be an object, got {raw_ava_control!r}")
        self.ava_control = normalise_ava_control_config(raw_ava_control)
        if self.ava_control["enabled"]:
            if not self.ava_control["class_distribution"] and not any(
                o["class_distribution"] for o in self.ava_control["depth_overrides"]
            ):
                raise ValueError("ava_control.enabled needs a non-empty class_distribution")
            self.ava_control["recipe_applied"] = True
        # Optional overrides of the "physical" RPM parameters
        # (rockphysics.rpm_physical.PhysicalParams); ignored by other RPMs.
        self.physical_rpm = d.get("physical_rpm") or {}
        if not isinstance(self.physical_rpm, dict):
            raise ValueError(f"physical_rpm must be an object, got {self.physical_rpm!r}")
        if self.project == "physical":
            from rockphysics.rpm_physical import PhysicalParams

            PhysicalParams.from_config(self.physical_rpm)  # fail fast on bad values
        if self.ava_control["enabled"]:
            from rockphysics.RockPropertyModels import select_rpm

            from datagenerator.ava_recipes import unadmitted_ava_classes

            rpm = select_rpm(self)
            if not getattr(rpm, "supports_recipes", False):
                raise ValueError(
                    f"ava_control.enabled needs an RPM with AVA recipe support; project "
                    f"{self.project!r} has none (use \"physical\")"
                )
            # Approximate the run's water depth by the configured seabed depth
            # (metres); the run re-checks recipes with the real seabed.
            if hasattr(rpm, "set_water_depth") and not rpm.water_depth_from_config:
                rpm.set_water_depth(float(np.mean(d["seabed_min_depth"])))
            requested = set(self.ava_control["class_distribution"])
            for override in self.ava_control["depth_overrides"]:
                requested |= set(override["class_distribution"])
            from datagenerator.ava import AVA_V0_RECIPES

            library = AVA_V0_RECIPES
            if self.ava_control["fluid_policy"] == "match":
                # closures hold oil or gas, so only hydrocarbon recipes can apply
                library = {c: [r for r in lst if r.fluid_type != "brine"]
                           for c, lst in AVA_V0_RECIPES.items()}
            bad = unadmitted_ava_classes(
                rpm, requested, recipes=library,
                zoeppritz_form=self.zoeppritz_form,
                class_scheme=self.ava_control["class_scheme"],
            )
            if bad:
                raise ValueError(
                    f"ava_control requests AVA class(es) {bad} but no recipe reaches them on "
                    f"the {self.project!r} rock physics with class_scheme "
                    f"{self.ava_control['class_scheme']!r} and fluid_policy "
                    f"{self.ava_control['fluid_policy']!r}; drop them from class_distribution "
                    "or change physical_rpm (see docs/ava-recipes-public-rpm.md)"
                )

        _proj_basename = os.path.basename(os.path.normpath(self.project_folder))
        self.gather_store_path = os.path.join(
            self.work_folder, _proj_basename, "gathers.zarr"
        )

        # print em
        self.__repr__()

    def _set_test_mode(self, size_x: int = 50, size_y: int = 50) -> None:
        """
        Set test mode
        -------------

        Sets whether the parameters for testinf mode. If no size integer
        is provided is defaults to 50.

        This value is a good minimum because it allows for the 3D model
        to be able to contain faults and other objects inside.

        Parameters
        ----------
        size_x : `int`
        The parameter that sets the size of the model in the x direction
        size_y : `int`
        The parameter that sets the size of the model in the y direction

        Returns
        -------
        None
        """

        # Set output model folder in work_folder location but with same directory name as project_folder
        normpath = (
            os.path.normpath(self.project_folder) + "_test_mode_"
        )  # strip trailing / if added
        new_project_folder = os.path.join(self.work_folder, os.path.basename(normpath))
        # Put all folders inside project folder for easy deleting
        self.work_folder = new_project_folder
        self.project_folder = new_project_folder
        self.work_subfolder = os.path.join(
            new_project_folder, os.path.basename(self.work_subfolder)
        )
        if self.runid:
            # Append runid if provided
            self.temp_folder = f"{self.temp_folder}_{self.runid}__{self.date_stamp}"
        else:
            self.temp_folder = os.path.abspath(
                os.path.join(self.work_folder, f"temp_folder__{self.date_stamp}")
            )
        # Set smaller sized model
        self.cube_shape = tuple([size_x, size_y, self.cube_shape[-1]])
        # Recalculate gather_store_path after folders changed
        _proj_basename = os.path.basename(os.path.normpath(self.project_folder))
        self.gather_store_path = os.path.join(
            self.work_folder, _proj_basename, "gathers.zarr"
        )
        # Print message to user
        print(
            "{0}\nTesting Mode\nOutput Folder: {1}\nCube_Shape: {2}\n{0}".format(
                36 * "-", self.project_folder, self.cube_shape
            )
        )

    def _fault_settings(self) -> None:
        """
        Set Fault Settings
        -------------

        Sets the parameters that will be used to generate faults throughout
        the synthetic model.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # Fault parameters
        self.low_fault_throw = 5.0 * self.infill_factor
        self.high_fault_throw = 35.0 * self.infill_factor

        # mode & clustering are randomly chosen
        self.mode = self.rng.choice([0, 1, 2], 1)[0]
        self.clustering = self.rng.choice([0, 1, 2], 1)[0]

        if self.mode == 0:
            # As random as it can be
            self.number_faults = self._draw_fault_count(
                self.min_number_faults, self.max_number_faults
            )
            self.fmode = "random"

        elif self.mode == 1:
            if self.clustering == 0:
                self.fmode = "self_branching"
                # Self Branching. avoid large fault
                self.number_faults = self._draw_fault_count(3, 9)
                self.low_fault_throw = 5.0 * self.infill_factor
                self.high_fault_throw = 15.0 * self.infill_factor
            if self.clustering == 1:
                # Stair case
                self.fmode = "stair_case"
                self.number_faults = self._draw_fault_count(
                    5, self.max_number_faults, min_required=2
                )
            if self.clustering == 2:
                # Relay ramps
                self.fmode = "relay_ramp"
                self.number_faults = self._draw_fault_count(3, 9)
                self.low_fault_throw = 5.0 * self.infill_factor
                self.high_fault_throw = 15.0 * self.infill_factor
        elif self.mode == 2:
            # Horst and graben
            self.fmode = "horst_and_graben"
            self.number_faults = self._draw_fault_count(3, 7, min_required=2)

        self.fault_param = [
            str(self.mode) + str(self.clustering),
            self.number_faults,
            self.low_fault_throw,
            self.high_fault_throw,
        ]

    def _draw_fault_count(self, legacy_low: int, legacy_high: int, min_required: int = 1):
        """Draw the number of faults for the current fault mode.

        Default (``fault_count_from_config`` false): exactly the legacy draw
        ``rng.integers(legacy_low, legacy_high)`` (``legacy_high`` exclusive),
        so RNG consumption and results are unchanged. The legacy bounds are
        hard-coded per mode, and ``max_number_faults <= 5`` raises ValueError
        in stair_case mode.

        Opt-in (``fault_count_from_config`` true): every mode draws one value
        uniformly from the *inclusive* range
        ``[max(min_number_faults, min_required), max_number_faults]``; the legacy
        bounds are ignored. Same number of RNG draws (one) per call.
        ``min_required`` is the smallest count the fault builder supports for the
        mode (stair_case and horst_and_graben fail with a single fault).
        ``validate_fault_count_config`` already rejects ``max_number_faults < 2``
        when the flag is on; the check below is kept as a second line of defence.
        """
        if getattr(self, "fault_count_from_config", False):
            low = max(self.min_number_faults, min_required)
            if low > self.max_number_faults:
                raise ValueError(
                    f"fault mode '{self.fmode}' needs at least {min_required} faults "
                    f"but max_number_faults={self.max_number_faults} "
                    "(fault_count_from_config is true). Increase max_number_faults "
                    "to >= 2 or change the seed."
                )
            return self.rng.integers(low, self.max_number_faults + 1)
        return self.rng.integers(legacy_low, legacy_high)

    def _get_commit_hash(self) -> str:
        """
        Get Commit Hash
        -------------

        Gets the commit hash of the current git repository.

        #TODO Explain what this is for exactly

        Parameters
        ----------
        None

        Returns
        -------
        sha : `str`
            The commit hash of the current git repository
        """

        try:
            sha = (
                subprocess.check_output(["git", "rev-parse", "HEAD"])
                .decode("utf-8")
                .strip()
            )
        except CalledProcessError:
            sha = "cwd not a git repository"
        return sha

    def _write_initial_model_parameters_to_logfile(self) -> None:
        """
        Write Initial Model Parameters to Logfile
        ----------------------------------------

        Method that writes the initial parameters set for the model
        to the logfile.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        _sha = self._get_commit_hash()
        self.write_to_logfile(
            f"SHA: {_sha}", mainkey="model_parameters", subkey="sha", val=_sha
        )
        self.write_to_logfile(
            f"modeling start time: {self.start_time}",
            mainkey="model_parameters",
            subkey="start_time",
            val=self.start_time,
        )
        self.write_to_logfile(
            f"project_folder: {self.project_folder}",
            mainkey="model_parameters",
            subkey="project_folder",
            val=self.project_folder,
        )
        self.write_to_logfile(
            f"work_subfolder: {self.work_subfolder}",
            mainkey="model_parameters",
            subkey="work_subfolder",
            val=self.work_subfolder,
        )
        self.write_to_logfile(
            f"cube_shape: {self.cube_shape}",
            mainkey="model_parameters",
            subkey="cube_shape",
            val=self.cube_shape,
        )
        self.write_to_logfile(
            f"incident_angles: {self.incident_angles}",
            mainkey="model_parameters",
            subkey="incident_angles",
            val=self.incident_angles,
        )
        self.write_to_logfile(
            f"number_faults: {self.number_faults}",
            mainkey="model_parameters",
            subkey="number_faults",
            val=self.number_faults,
        )
        self.write_to_logfile(
            f"lateral_filter_size: {self.lateral_filter_size}",
            mainkey="model_parameters",
            subkey="lateral_filter_size",
            val=self.lateral_filter_size,
        )
        self.write_to_logfile(
            f"salt_inserted: {self.include_salt}",
            mainkey="model_parameters",
            subkey="salt_inserted",
            val=self.include_salt,
        )
        self.write_to_logfile(
            f"salt noise_stretch_factor: {self.noise_stretch_factor:.2f}",
            mainkey="model_parameters",
            subkey="salt_noise_stretch_factor",
            val=self.noise_stretch_factor,
        )
        self.write_to_logfile(
            f"bandpass_bandlimits: {self.lowfreq:.2f}, {self.highfreq:.2f}"
        )
        self.write_to_logfile(
            msg=None,
            mainkey="model_parameters",
            subkey="bandpass_bandlimit_low",
            val=self.lowfreq,
        )
        self.write_to_logfile(
            msg=None,
            mainkey="model_parameters",
            subkey="bandpass_bandlimit_high",
            val=self.highfreq,
        )
        self.write_to_logfile(
            f"sn_db: {self.sn_db:.2f}",
            mainkey="model_parameters",
            subkey="sn_db",
            val=self.sn_db,
        )
        self.write_to_logfile(
            f"initial layer depth stdev (flatness of layer): {self.initial_layer_stdev:.2f}",
            mainkey="model_parameters",
            subkey="initial_layer_stdev",
            val=self.initial_layer_stdev,
        )

    @staticmethod
    def year_plus_fraction() -> str:
        """Year Plus Fraction — returns a compact timestamp string."""
        return datetime.datetime.now().strftime("%m%d_%H%M")

    def setup_model_store(self, path=None, in_memory=None) -> None:
        """Set up the zarr scratch store for this model run."""
        if in_memory is None:
            in_memory = getattr(self, 'model_store_in_memory', False)
        if in_memory:
            store = zarr.storage.MemoryStore()
        else:
            store_path = path or os.path.join(self.temp_folder, "model_data.zarr")
            store = zarr.storage.LocalStore(store_path)
        self.model_store = zarr.open_group(store=store, mode="w")

    def create_array(self, name: str, shape: tuple, dtype: str = "float32") -> zarr.Array:
        """Create (or overwrite) a named array in the model store."""
        return self.model_store.create_array(name, shape=shape, dtype=dtype, overwrite=True)

    def remove_array(self, dset_name: str) -> None:
        """Remove a named array from the model store if it exists."""
        if dset_name in self.model_store:
            del self.model_store[dset_name]


def triangle_distribution_fix(left, mode, right, random_seed=None):
    """
    Triangle Distribution Fix
    -------------------------

    Draw samples from the triangular distribution over the interval [left, right] with modifications.

    Ensure some values are drawn at the left and right values by enlarging the interval to
    [left - (mode - left), right + (right - mode)]

    Parameters
    ----------
    left: `float`
        lower limit
    mode: `float`
        mode
    right: `float`
        upper limit
    random_seed: `int`
        seed to set numpy's random seed

    Returns
    -------
    sn_db: `float`
        Drawn samples from parameterised triangular distribution
    """
    sn_db = 0
    while sn_db < left or sn_db > right:
        if random_seed:
            np.random.seed(random_seed)
        sn_db = np.random.triangular(left - (mode - left), mode, right + (right - mode))

    return sn_db
