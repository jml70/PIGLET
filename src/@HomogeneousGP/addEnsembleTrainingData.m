function addEnsembleTrainingData(obj, ensemble)
    % addEnsembleTrainingData
    % 
    % adds a set of realisations of the process weights to the training data
    % to update the estimate of model hyperparameters later
    % 
    % Input parameters:
    %   ensemble    (1,1)   structure containing the following fields    %
    %   size        (1,1)   number of realisations in the ensemble
    %   weights     (:,T)   conditional realisations of process weights given the input data
    %   meanWeights (:,1)   mean of the conditional distribution
    %   input.pos   (3,P)   positions of input locations
    %   input.vel   (3,P)   velocity observations at input locations
    arguments
        obj         (1,1)       HomogeneousGP
        ensemble    (1,1)       struct
    end

    %% validate inputs
    if size(ensemble.weights, 3) == 1
        % if weights are given as real-valued fields, convert to Fourier coefficients
        ensemble.weights    = obj.toTensorWeights(ensemble.weights, 'Normalised', ensemble.normalised);
    end
    if size(ensemble.meanWeights, 3) == 1
        % if meanWeights are given as real-valued fields, convert to Fourier coefficients
        ensemble.meanWeights = obj.toTensorWeights(ensemble.meanWeights, 'Normalised', ensemble.normalised);
    end
    P               = size(ensemble.input.pos,2);
    assert(obj.timeDimension == false, 'only single time correlation is supported')
    assert(size(ensemble.input.vel,2) == P, 'vel must have size (3,%d)', P);
    assert(isequal(size(ensemble.weights,3,4,5), obj.n_x), ...
        'weights must have size (3,%d,%d,%d,%d)', size(ensemble.weights,2), obj.n_x(1), obj.n_x(2), obj.n_x(3));
    assert(isequal(size(ensemble.meanWeights,3,4,5), obj.n_x), ...
        'meanWeights must have size (3,%d,%d,%d,%d)', size(ensemble.meanWeights,2), obj.n_x(1), obj.n_x(2), obj.n_x(3));

    %% evaluate noise on conditional paths
    % this takes a sample of the realisations of the Gaussian process
    % and compares their values to the observations to infer the noise
    input               = ensemble.input.vel; % 3,P
    input_interp        = obj.designMatrixProduct(ensemble.weights, ensemble.input.pos);% 3,P,n_paths
    input_noise         = input - input_interp;% 3,P,n_paths
    % noise statistics
    input_energy        = mean(input.^2,'all');
    input_noise_energy  = mean(input_noise.^2, 'all');
    input_SNR           = input_energy/input_noise_energy;
    % average noise on each data point over n_paths realisations
    input_noise_var     = mean(input_noise.^2,[2 3]);
    % update model of noise
    obj.CtY_noise       = obj.CtY_noise + input_noise_var * P;
    obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
    obj.n_train_noise   = obj.n_train_noise + P;

    fprintf('      mean square signal: %g\n', input_energy);
    fprintf('      mean square noise:  %g %g %g\n', input_noise_var);
    if isscalar(obj.noiseVariance)
        fprintf('      model noise:        %g\n', obj.noiseVariance);
    else
        fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    end
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(input_SNR));

    %% add realisations to training data
    obj.meanWeightSum = obj.meanWeightSum   + ensemble.meanWeights;
    obj.nWeightSum    = obj.nWeightSum      + 1;
    % evaluate fluctuation with respect to process mean
    weights           = ensemble.weights - obj.meanWeights; % zero-mean fluctuations
    % convert to complex-valued weights for use with pagemtimes
    weightVar         = pagemtimes(weights, 'none', weights, 'ctranspose');
    obj.varWeightSum  = obj.varWeightSum    + weightVar;
    obj.nWeightVarSum = obj.nWeightVarSum   + size(weights,2);
    