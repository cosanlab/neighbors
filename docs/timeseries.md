# Working with Time-Series Data
A unique feature of this toolbox, is that it has also been designed to work with time-series data.

For example, model instances can be downsampled across items, where items refers to time samples. You must specify the `sampling_freq` of the data, and the target `n_samples`, which is interpreted according to a `target_type` of `['hz','samples','seconds']`.  Downsampling is performed by averaging over bin windows.  In this example we downsample a dataset from 10Hz to 5Hz.

```python
cf.downsample(n_samples=5, sampling_freq=10, target_type='hz')
```

It is also possible to leverage presumed autocorrelation when training models by using the `dilate_by_nsamples=n_samples` keyword.  This flag will convolve a boxcar kernel of width `n_samples` with each user's observed ratings.  The dilation will be centered on each sample. For example, a width of 5 fills the two preceding and two following samples around each observation. Odd widths center exactly on an observation; even widths are centered between samples and use NumPy's `same` convolution alignment. Samples covered by overlapping kernels receive the mean, rather than the sum, of the surrounding observations. The intuition here is that if a subject rates an item at a given time point, say '50', they likely will have rated time points immediately preceding and following similarly (e.g., `[50,50,50]`).  This is due to autocorrelation in the data.  More presumed autocorrelation will likely benefit from a higher number of samples being selected.  This will allow time series that are sparsely sampled to be estimated more accurately. After fitting, `model.transform()` restores the original observed ratings and uses model predictions only for the originally missing samples; pass `return_only_predictions=True` to return model predictions at every sample instead.

```python
cf = NNMF_sgd(ratings, n_mask_items=.5)
cf.fit(n_iterations = 100,
     user_fact_reg=1.0,
     item_fact_reg=0.001, 
     user_bias_reg=0,
     item_bias_reg=0,
     learning_rate=.001,
     dilate_by_nsamples=20)
cf.summary()
```

Dilation is not the only option. `NNMF_sgd.fit(temporal_reg=...)` leaves the data alone and penalizes predictions that change quickly from one time-point to the next, and `BPMF.fit(temporal_order=...)` learns how much to smooth from the data. See the [NNMF_sgd guide](models/nnmf_sgd.md#time-series-data-a-temporal-penalty), the [BPMF guide](models/bpmf.md#time-series-data-a-temporal-prior) and the [time-series tutorial](examples/timeseries-data.ipynb).
