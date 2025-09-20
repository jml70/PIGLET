function out = interpolateApprox(obj, query, pos, vel, m, n, options)
    % interpolate data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression
    %
    % use an approximate method based on PCG to solve the Kriging equations
    %
    % Input:
    %   query       (3,Q)   spatial coordinates of Q query points
    %   pos         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   vel         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: velocity sampled at each of P(m) points
    %   m           (1,M)   timesteps tau(m) of data points
    %   n           (1,1)   timestep  tau(n) of query points
    % Optional arguments:
    %   LowMemory   (1,1)   flag to use low memory algorithm. this avoids
    %                       formulating the covariance matrix explicitly, but reduces speed
    %   Uncertainty (1,1)   flag to compute measurement uncertainty. not
    %                       compatible with LowMemory option
    %
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   Kriging interpolation of feature data at Q query points
    %   uncertainty (3,Q)   uncertainty in reconstruction, (NaN)
    %   vel_noise   (1,M)   cell array with estimate of noise on each measured velocity input
    %   vel_noise_var (1,1) mean square noise estimate in velocity input
    arguments
        obj         (1,1)   TwoPointTwoTimeCorrelation
        query       (3,:)   double
        pos         (1,:)   cell
        vel         (1,:)   cell
        m           (1,:)   {mustBeInteger,mustBePositive}
        n           (1,1)   {mustBeInteger,mustBePositive}
        options.LowMemory   (1,1) logical = false 
        options.Uncertainty (1,1) logical = false
    end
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
    assert(all(cellfun(@(x)size(x,1)==3,pos)), 'xm must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,vel)), 'um must be a cell array of 3 x P(m) matrices');
    
    %% initialise output structure
    out                = struct();
    out.position       = query;
    out.velocity       = nan(size(query));
    out.uncertainty    = nan(size(query));
    out.vel_noise      = []; % estimated noise in input
    out.vel_noise_var  = 0;  % variance of error in input

    %% event covariance in ordinary kriging case
    fprintf('   evaluating event covariance ...');
    tic;
    EE                  = cell(M, M);
    event               = [];
    event_var           = [];
    for i = 1 : M
        %% evaluate velocity fluctuation relative to mean
        uprime          = obj.reynolds(pos{i}, vel{i});
        uvar            = obj.reynoldsStress(pos{i});
        % evaluate normal Reynolds stress from one-point data
        % this includes the noise contribution
        uvar            = cat(2, uvar(:,1,1), uvar(:,2,2), uvar(:,3,3))';

        %% save in event vector
        event           = [event; uprime(:)]; %#ok<AGROW> 
        event_var       = [event_var; uvar(:)]; %#ok<AGROW> 

        %% evaluate covariance tensor
        if ~options.LowMemory
            for j = i : M
                EiEj        = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j));
                EiEj        = reshape(EiEj, [3*P(i) 3*P(j)]);
                EE{i,j}     = EiEj;
                EE{j,i}     = EiEj.';
            end
        end
    end
    eventsize           = numel(event);
    event_var           = max(0, event_var);% ensure positive
    fprintf('took %0.1f s\n', toc);

    %% evaluate whitened event vector
    fprintf('   evaluating whitened event ...\n');
    tic;
    % estimate tolerance for PCG
    % relative tolerance is defined as ||A*x-b||/||b||
    % if there is noise in b, we can tolerate a larger tolerance
    event_energy        = mean(event.^2);
    pcgtol              = min(1e-4, 0.1*mean(obj.noiseVariance)/event_energy);

    % define inner product of Kernel for noisy event
    function Ax = kernelInnerProduct(x,mdl,pos)
        % inner product with covariance tensor
        wmat        = reshape(x, size(pos{1}));
        Ax          = mdl.covarianceInnerProduct(pos(1), pos(1), {wmat}, 1, 1);
        Ax          = Ax(:);
        % add noise contribution in covariance matrix
        Ax          = Ax(:) + x.*mean(mdl.noiseVariance);
    end

    % solve with PCG
    if options.LowMemory
        if M ~= 1
            error('only single time instant is supported for low memory algorithm');
        end
        % solve for whitened event with PCG
        event_white     = minres(@(x) kernelInnerProduct(x,obj,pos), event, pcgtol, eventsize);
    else
        % PCG with event matrix
        % convert from cell array
        EE              = cell2mat(EE);
        EE              = reshape(EE, [eventsize eventsize]);
        % ensure event is symmetric
        EE              = 1/2*(EE+EE');
        % add noise model
        EE              = EE + speye(eventsize)*mean(obj.noiseVariance);
        % check smallest eigenvalue
        event_white     = EE \ event;
        % solve for whitened event with PCG
        %event_white = minres(EE, event, pcgtol, eventsize);
    end
    fprintf('   took %0.1f s\n', toc);

    %% evaluate measurement noise
    % this evaluates inner product between covariance of data
    % (without noise model) and whitened event. ideally, we should have
    %   EE*event_white = event
    % but the presence of noise and clipping means this is not so
    event_interp    = kernelInnerProduct(event_white,obj,pos) - mean(obj.noiseVariance) * event_white;
    event_noise     = event - event_interp;
    event_energy    = mean(event.^2);
    event_noise_energy=mean(event_noise.^2);
    event_SNR       = event_energy/event_noise_energy;
    % reorder to cell array corresponding to input
    out.vel_noise   = mat2cell(reshape(event_noise, 3, []), 3, P);
    out.vel_noise_var= event_noise_energy;
    fprintf('   mean square signal: %g\n', event_energy);
    fprintf('   mean square noise:  %g\n', event_noise_energy);
    fprintf('   model noise:        %g\n', mean(obj.noiseVariance));
    fprintf('   estimated SNR:      %.1f dB\n', 10*log10(event_SNR));

    %% add mean flow field
    fprintf('   reconstructing mean flow ... ');
    tic;
    [~,uq_bar]     = obj.reynolds(query, zeros(size(query)));
    fprintf('took %0.1f s\n', toc);

    %% reconstruct features at query points xq from whitened event
    fprintf('   reconstructing turbulent fluctuation ... ');
    tic;
    % evaluate in ordinary Kriging case
    event_white         = reshape(event_white, 3, []);
    um_white            = mat2cell(event_white, 3, P);
    uquery              = obj.covarianceInnerProduct({query}, pos, um_white, n, m);
    uquery              = reshape(uquery, [3 Q]);
    % add mean flow
    uquery              = uquery + uq_bar;
    fprintf('took %0.1f s\n', toc);
    out.velocity        = uquery;

    %% optionally evaluate uncertainty
    if ~options.Uncertainty
        return;
    end
    error('uncertainty calculation is not implemented for fast interpolation')
end