function out = interpolate(obj, query, pos, vel, m, n, options)
    % interpolate data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression
    %
    % Input:
    %   query       (3,Q)   spatial coordinates of Q query points
    %   pos         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   vel         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: velocity sampled at each of P(m) points
    %   acc         (1,M)   cell array, each entry contains
    %       [3,P(m)] double: acceleration sampled at each of P(m) points
    %   m           (1,M)   timesteps tau(m) of data points
    %   n           (1,1)   timestep  tau(n) of query points
    % Optional named parameters
    %   Robust          (1,1)   flag whether to use outlier rejection for robust regression
    %   RobustThreshold (1,1)   sigma-threshold at which to clip POD coefficients
    %   Uncertainty     (1,1)   flag to compute uncertainy
    %   UpdateTraining  (1,1)   flag to update training data
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   Kriging interpolation of feature data at Q query points
    %   uncertainty (3,Q)   uncertainty in reconstruction, if requested
    %   vel_noise   (1,M)   cell array with estimate of noise on each measured velocity input
    %   vel_noise_var (1,1) mean square noise estimate in velocity input
    %   outlier     (1,M)   cell array with flag indicating outliers
    arguments
        obj         (1,1)   TwoPointTwoTimeCorrelation
        query       (3,:)   double
        pos         (1,:)   cell
        vel         (1,:)   cell
        m           (1,:)   {mustBeInteger,mustBePositive}
        n           (1,1)   {mustBeInteger,mustBePositive}
        options.ApproximateKernel (1,1) = false; % use approximate method to evaluate input kernel
        options.Uncertainty (1,1) = false; % compute uncertainty
        options.UpdateTraining (1,1) = false;% update training data
        options.Robust      (1,1) = false; % use robust estimation using leave-one-out cross-validation
        options.RobustThreshold     (1,1) = 4;     % z-score threshold for outlier detection using LOO-CV
        options.KernelThreshold (1,1) = 4; % threshold for maximum z-score of whitened input
    end
    n_sigma             = options.RobustThreshold;
    M                   = length(m);
    P                   = cellfun(@(x) size(x,2), pos);
    Q                   = size(query,2);
    % particle cloud data must be right size
    assert(size(pos,2) == M, 'pos must be a cell vector [1,%d]', M);
    assert(size(vel,2) == M, 'vel must be a cell vector [1,%d]', M);           
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,pos)), 'pos must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,vel)), 'vel must be a cell array of 3 x P(m) matrices');
    
    %% initialise output structure
    out                = struct();
    out.position       = query;
    out.velocity       = nan(size(query));
    out.uncertainty    = nan(size(query));
    out.vgt            = nan(3,3,size(query,2));
    out.vel_noise      = []; % estimated noise in input
    out.vel_noise_var  = 0;  % variance of error in input
    out.outlier        = arrayfun(@(x) false(1,x), P, 'UniformOutput',false);

    %% sort input
    % this accelerates calculations for channel flow model
    for i = 1 : M
        [~,order] = sort(pos{i}(1,:));
        pos{i} = pos{i}(:,order);
        vel{i} = vel{i}(:,order);
    end

    %% evaluate two-point correlation of feature data
    fprintf('   evaluating %d x %d input covariance\n', sum(3*P), sum(3*P));
    tic;
    K_input                = cell(M, M);
    input_vec              = [];
    input_var              = [];
    
    for i = 1 : M
        %% evaluate velocity fluctuation relative to mean
        uprime          = obj.reynolds(pos{i}, vel{i});
        uvar            = obj.reynoldsStress(pos{i});
        % evaluate normal Reynolds stress from one-point data
        % this includes the noise contribution
        uvar            = cat(2, uvar(:,1,1), uvar(:,2,2), uvar(:,3,3))';

        %% save in event vector
        input_vec           = [input_vec; uprime(:)]; %#ok<AGROW> 
        input_var           = [input_var; uvar(:)]; %#ok<AGROW> 

        %% evaluate covariance tensor
        for j = i : M
            K_uu            = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j), 'Approximate', options.ApproximateKernel);
            K_uu            = reshape(K_uu, [3*P(i) 3*P(j)]);
            K_input{i,j}    = K_uu;
            K_input{j,i}    = K_uu.';
        end
    end

    %% convert from cell array
    inputsize               = numel(input_vec);
    K_input                 = cell2mat(K_input);
    K_input                 = reshape(K_input, [inputsize inputsize]);
    % ensure symmetric 
    K_input                 = 1/2 * (K_input + K_input.');

    %% add noise contribution on diagonal
    % add spatially uniform noise contribution to diagonal
    mean_noise_var          = obj.noiseVariance;
    if isscalar(mean_noise_var)
        % isotropic noise
        K_input_noise       = speye(inputsize) * mean_noise_var;
    else
        % anisotropic noise
        assert(numel(mean_noise_var) == 3, 'expected length(noise)==3');
        K_input_noise       = kron(speye(inputsize/3), diag(sparse(mean_noise_var)));
    end
    % add noise contribution to diagonal
    K_input             = K_input + K_input_noise;

    %% report
    fprintf('      |K| = %g\n', norm(K_input, 'fro'));
    fprintf('      took %0.1f s\n', toc);

    %% attempt cholesky decomposition
    tic;
    [L_K,cholesky_pivot] = chol(K_input, 'lower');
    fprintf('   cholesky decomposition took %0.2f s\n', toc);
    if cholesky_pivot ~= 0
        warning('cholesky decomposition failed at pivot %d of %d', cholesky_pivot, inputsize);
    end

    %% evaluate whitened event
    if cholesky_pivot ~= 0
        %% ensure positive definite condition
        % matrix is not definite, truncate to retain only 99.99% of signal
        % energy
        tic;
        fprintf('   cholesky decomposition failed. repairing kernel. \n')
        fprintf('   solving for eigenvalues...\n');% ensure symmetric correlation matrix
        
        %% find eigenvalues, sorted in descending magnitude
        trK                 = trace(K_input);
        [K_U,K_eigs]        = eig(K_input);
        [K_eigs,order]      = sort(real(diag(K_eigs)), 'descend');
        K_U                 = K_U(:,order);
    
        fprintf('      max eig:   %f\n', max(K_eigs));
        fprintf('      min eig:   %f\n', min(K_eigs));
        fprintf('      avg noise: %g\n', mean(mean_noise_var));
        fprintf('      %6d / %6d eigs > 0\n', nnz(K_eigs>0), numel(K_eigs));
        fprintf('      %6d / %6d eigs > %g\n', ...
            nnz(K_eigs>min(mean_noise_var)), ...
            numel(K_eigs), min(mean_noise_var));
        fprintf('      took %0.1f s\n', toc);

        %% solve using truncated modes
        energy_frac     = 0.9999;% aim to recover 99.99% of signal energy
        n_modes         = find(cumsum(K_eigs)>trK*energy_frac, 1, 'first');
        if isempty(n_modes)
            n_modes     = inputsize;
        end

        K_total_energy     = sum(K_eigs);% represents energy of underlying signal
        EE_truncated_energy = sum(K_eigs(1:n_modes));% represents energy contained in truncated signal
        EE_norm             = sum(K_eigs.^2);% frobenius norm of EE
        EE_error_norm       = sum(K_eigs(n_modes+1:end).^2);% frobenius norm of residual
        fprintf('   reconstructing, %d/%d modes\n', n_modes, inputsize);
        fprintf('      |EE| = %g\n', sum(K_eigs.^2));
        fprintf('      |EE - EE+| = %g = %5.2f%%\n', EE_error_norm, EE_error_norm/EE_norm*100);
        fprintf('      tr(EE ) = %g\n', K_total_energy);
        fprintf('      tr(EE+) = %g\n', EE_truncated_energy);
        fprintf('      %0.2f%% of energy captured\n', EE_truncated_energy/K_total_energy*100);
        
        
        K_Sigma_vec     = K_eigs(1:n_modes);
        K_U             = K_U(:,1:n_modes);
        assert(all(K_Sigma_vec>0), 'event variance must be positive');

        % event_white = U*inv(S)*U' * event
        %K_inv           = K_U * diag(1./K_Sigma_vec) * K_U';
        %K_inv           = 1/2*(K_inv+K_inv');% ensure Hermitian
        %input_white     = K_inv * input_vec(:);

        % solve for K_inv = L_K_inv' * L_K_inv
        % (L_K_inv does not have to be lower triangular)
        L_K_inv         = diag(1./sqrt(K_Sigma_vec)) * K_U';
        
        fprintf('   K^-1 took %0.1f s\n', toc);
    else
        tic;
        % matrix is definite, do not truncate modes
        n_modes         = inputsize;
        % solve for K_yy^-1 = L_K_inv' * L_K_inv using Cholesky decomposition
        % K_yy = L_K * L_K'
        % K_yy^-1 = inv(L_K') * inv(L_K)
        % y_white = L_K' \ (L_K \ y_vec)
        L_K_inv         = inv(L_K);
        fprintf('   K^-1 took %0.1f s\n', toc);
    end

    % evaluate whitened event by projecting onto POD mode and
    % normalising by standard deviation
    % this solves
    %   input_white = K_yy \ input_vec(:)
    %               = L_K_inv' * L_K_inv * input_vec(:)
    % but clips out extreme events so that
    %  L_K_inv' * input_vec(:) does not exceed the prescribed threshold
    tic;
    fprintf('   solving for whitened input ...\n');
    K_inv           = L_K_inv' * L_K_inv;
    input_white     = obj.whitenInput(L_K_inv, input_vec, options.KernelThreshold);
    fprintf('   whitening input took %0.1f s\n', toc);

    %% evaluate measurement noise
    fprintf('   evaluating measument noise...\n');
    % this evaluates inner product between covariance of data
    % (without noise model) and whitened event. ideally, we should have
    %   K_input*input_white = input_vec
    % but the presence of noise and clipping means this is not so
    input_interp        = (K_input-K_input_noise) * input_white;
    input_noise         = input_vec - input_interp;
    input_energy        = mean(input_vec.^2);
    input_noise_energy  = mean(input_noise.^2);
    input_SNR           = input_energy/input_noise_energy;
    % reorder to cell array corresponding to input
    out.vel_noise       = mat2cell(reshape(input_noise, 3, []), 3, P);
    out.vel_noise_var   = input_noise_energy;
    fprintf('      mean square signal: %g\n', input_energy);
    fprintf('      mean square noise:  %g\n', input_noise_energy);
    fprintf('      rms noise:          %g\n', sqrt(input_noise_energy));
    fprintf('      max noise:          %g\n', max(abs(input_noise)));
    if isscalar(obj.noiseVariance)
        fprintf('      model noise:        %g\n', obj.noiseVariance);
    else
        fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    end
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(input_SNR));

    %% do leave-one-out cross-validation
    % equations 5.12 from Rasmussen 
    loocv_mean      = input_vec - input_white ./ diag(K_inv);
    loocv_var       = 1 ./ diag(K_inv);
    % compute z-score from leave-one-out cross-validation
    loocv_zscore    = (input_vec - loocv_mean) ./ sqrt(loocv_var);
    % identify outliers
    loocv_outlier   = abs(loocv_zscore) > n_sigma;
    n_outlier       = nnz(loocv_outlier);
    fprintf('      mean-square z-score:%g\n', mean(loocv_zscore.^2));
    fprintf('      %d inputs were outside |z| > %0.2f\n', n_outlier, n_sigma);

    %% robust fitting using subset of input data
    if options.Robust
        assert(M == 1, 'robust outlier rejection implemented only for M=1')
        
        b_outlier       = any(reshape(loocv_outlier, 3, []), 1);
        b_keep          = ~b_outlier;
        pos             = {pos{1}(:,b_keep)};
        vel             = {vel{1}(:,b_keep)};
        fprintf('   rejected %d inputs, performing regression to remaining %d inputs\n', nnz(b_outlier), nnz(b_keep));
        out             = obj.interpolate(query, pos, vel, m, n, ...
            'ApproximateKernel', options.ApproximateKernel, ...
            'Uncertainty', options.Uncertainty, ...
            'UpdateTraining', options.UpdateTraining, ...
            'Robust', false, 'RobustThreshold', options.RobustThreshold);
        out.outlier{1}  = b_outlier;
        return
    end

    %% add mean flow field
    fprintf('   reconstructing mean flow ... ');
    tic;
    [~,uq_bar]     = obj.reynolds(query, zeros(size(query)));
    fprintf('took %0.1f s\n', toc);

    %% reconstruct features at query points xq from whitened event
    fprintf('   reconstructing turbulent fluctuation ... ');
    tic;
    % evaluate in ordinary Kriging case
    input_white     = reshape(input_white, 3, []);
    vel_white       = mat2cell(input_white, 3, P);
    uquery          = obj.covarianceInnerProduct({query}, pos, vel_white, n, m, 'Approximate', true);
    uquery          = reshape(uquery, [3 Q]);
    % add mean flow
    uquery              = uquery + uq_bar;
    fprintf('took %0.1f s\n', toc);
    out.velocity        = uquery;

    %% optionally, add training data
    if options.UpdateTraining
        fprintf('   updating training data...\n');
        tic;
        obj.addTrainingData(pos, vel_white, K_inv);
        fprintf('   took %0.1f s\n', toc);
    end

    %% optionally evaluate uncertainty
    if ~options.Uncertainty
        return;
    end
    error('stop, this needs to be fixed')
    assert(M == 1 && m == n, 'uncertainty only implemented for M=N=1');
    fprintf('   evaluating kriging uncertainty... ');
    t_uncert    = tic;
    u_var       = obj.variance(query); % 3 x Q array
    u_energy    = sum(u_var,'all');
    chunksize   = feature('numcores')*16;
    for mode0 = 1 : chunksize : n_modes
        mode    = mode0 : min(mode0+chunksize-1, n_modes);
        chunklen= length(mode);
        uvec    = reshape(L_K_inv(mode,:)', [3 P chunklen]); 
        tic;
        C_dot_u = obj.covarianceInnerProduct({query}, pos(1), {uvec}, 1, 1, 'Approximate', true);
        u_var   = u_var - sum(C_dot_u.^2,3);  % 3 x Q array;
        E_frac  = 1-sum(u_var,'all')/u_energy;
        fprintf('modes %d:%d took %g s, have accounted for %0.4f%% of total variance\n', mode([1 end]), toc, 100*E_frac);
    end

    fprintf('took %0.1f s\n', toc(t_uncert));
    out.uncertainty = u_var;
    return;

    %% optionally evaluate uncertainty
    if ~options.Uncertainty
        return;
    end
    error('stop, this needs to be fixed')
    assert(M == 1 && m == n, 'uncertainty only implemented for M=N=1');
    fprintf('   evaluating kriging uncertainty...\n');
    tic;
    chunksize       = ceil(4e5/P);% requires some tuning for cache optimisation
    qstart          = 1 : chunksize : Q;
    qend            = min(Q, qstart+chunksize-1);
    nchunk          = length(qstart);
    u_var_ary       = cell(1, nchunk);
    % variance, according to model, which tends to underestimate
    u_var_query     = obj.variance(query); % 3 x Q
    
    for chunk = 1 : length(qstart)
        tic;
        % see Cressie & Johannesson 2008 Fixed Rank Kriging for
        % very large spatial datasets, equation 2.10
        qq          = qstart(chunk) : qend(chunk);
        % covariance tensor for this data point, (3,P,3,numel(qq))
        K_yz        = obj.covarianceTensor(pos{1}, query(:,qq), m, n, 'Approximate', true); % Rij(x_p, x_q) at t=0
        % solve for the Kriging standard error 
        K_yz        = reshape(K_yz, [3*P, 3*numel(qq)]);
        
        LtC         = L_K' \ K_yz;
        UtC         = K_U' * K_yz; % (n_modes, 3*numel(qq))
        k_dot_C     = sum(UtC.^2 ./ K_Sigma_vec(:), 1);
        k_dot_C     = reshape(k_dot_C, 3, []);
        % evaluate autocorrelation
        u_var       = u_var_query(:,qq) - k_dot_C;
        u_var_ary{1,chunk} = u_var;
        fprintf('chunk %d of %d took %0.1fs\n', chunk, length(qstart), toc);
    end
    u_var           = cell2mat(u_var_ary);
    fprintf('took %0.1f s\n', toc);
    out.uncertainty = u_var;
end