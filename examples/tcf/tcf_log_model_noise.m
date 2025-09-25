makepath;
src_dir            = '/scratch/jml1g18/tcf/Re180/';
n_downsample_range = [32 8 2];
n_train_range      = [72 360 1512];
n_noise_range      = [1];
epoch_range        = 0:5;

model_pat           = '%s/downsample%dx/noise%d/%d/epoch%d/GPModel.mat';

[epoch,n_train,noise,n_downsample] = ndgrid(epoch_range,n_train_range,n_noise_range,n_downsample_range);
n_models            = numel(epoch);

fid                 = fopen('noise.csv','a');

fprintf(fid, 'path,n_downsample,noise,n_train,epoch,noise_var\n');

for it=1:n_models
    model           = sprintf(model_pat, src_dir, n_downsample(it), noise(it), n_train(it), epoch(it));
    fprintf('%s\n',model);
    try
        fs          = load(model);
        noise_var   = fs.correlation.noiseVariance;
        fprintf('noise=%g\n', noise_var);

        % write to CSV
        fprintf(fid,'%s,', model);
        fprintf(fid,'%d,', n_downsample(it));
        fprintf(fid,'%d,', noise(it));
        fprintf(fid,'%d,', n_train(it));
        fprintf(fid,'%d,', epoch(it));
        fprintf(fid,'%e\n', noise_var);
    catch exception
        warning('failed to process %s', model);
    end
end

fclose(fid);