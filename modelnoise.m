src_dir            = '/scratch/jml1g18/tcf/Re180/';
n_downsample_range = [32 8 2];
n_train_range      = [72 360 1512];
n_noise_range      = [1];
epoch_range        = 0:5;

model_pat           = '%s/downsample%d/noise%d/%d/epoch%d/GPModel.mat';

[epoch,n_train,noise,n_downsample] = ndgrid(epoch_range,n_train_range,n_noise_range,n_downsample_range);
n_models            = numel(epoch);
for it=1:n_models
    model           = sprintf(model_pat, n_downsample(it), noise(it), n_train(it), epoch(it));
    fprintf('%s\n',model);
    try
        fs          = load(model);
        noise_var   = fs.correlation.noiseVariance;
        fprintf('%s\t', model);
        fprintf('%d\t', n_downsample(it));
        fprintf('%d\t', noise(it));
        fprintf('%d\t', n_train(it));
        fprintf('%d\t', epoch(it));
        fprintf('%e\n',noise_var);
    catch exception
        warning('failed to process %s', model);
    end
end
