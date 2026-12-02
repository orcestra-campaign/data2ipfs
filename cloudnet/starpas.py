import numcodecs
import numpy as np
import xarray as xr


def get_chunks(sizes):
    match tuple(sizes.keys()):
        case ("time",):
            chunks = {
                "time": 2**20,
            }
        case (single_dim,):
            chunks = {
                single_dim: sizes[single_dim],
            }
        case _:
            chunks = {}

    return tuple(chunks[d] for d in sizes)


def get_encoding(dataset):
    numcodecs.blosc.set_nthreads(1)  # IMPORTANT FOR DETERMINISTIC CIDs
    compressor = numcodecs.Blosc("zstd", shuffle=1, clevel=6)

    return {
        var: {
            "compressor": compressor,
            "chunks": get_chunks(dataset[var].sizes),
        }
        for var in dataset.variables
    }


def pack_values(dx):
    if "scale_factor" not in dx.encoding:
        return dx

    scale_factor = dx.encoding["scale_factor"]
    add_offset = dx.encoding.get("add_offset", 0)
    fill_value = dx.encoding.get("_FillValue")
    dtype = dx.encoding.get("dtype", np.int32)

    packed_values = ((dx - add_offset) / scale_factor).round().astype(dtype)
    packed_values[dx.isnull().values] = fill_value

    return xr.DataArray(
        name=dx.name,
        dims=dx.dims,
        data=packed_values,
        attrs={
            "add_offset": add_offset,
            "scale_factor": scale_factor,
            "_FillValue": fill_value,
            **dx.attrs,
        },
    )


def drop_outliers(dx):
    is_in_region = (dx.lon < -18) & (dx.lat > 1)
    return dx.where(is_in_region.load(), drop=True)


def _main():
    ds = xr.open_mfdataset("l1b_zarr/*.zarr").sortby("time")
    ds = (
        ds.load()
        .pipe(drop_outliers)
        .assign({v: pack_values(da) for v, da in ds.items()})
        .drop_vars(["lat", "lon"])
        .assign_attrs(
            references=",".join(
                (
                    '"Cloud radar data: Foth, A.. (2025). Cloud radar and Cloudnet on RV Meteor during BOWTIE. ipfs://bafybeigvbfdpib7u7eq2inssdsj34lufti57shbgv2vfrhd7fu5alrlcru"',
                    "Firmware: https://doi.org/10.5281/ZENODO.22769719",
                )
            ),
            featureType="trajectory",
        )
    )

    ds.to_zarr(
        "starpas.zarr",
        encoding=get_encoding(ds),
        zarr_format=2,
        mode="w",
    )


if __name__ == "__main__":
    _main()
