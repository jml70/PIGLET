function [RLL, RNN, RSS] = correlation(obj, ri, lag, options)
    % [RLL, RNN] = correlation(r, derivative)
    %
    % Evaluate the longitudinal and transverse correlation 
    % functions at scalar separation r
    %
    % Optionally, if derivative is specified, evaluate instead the
    % derivative d^p/dr^p RLL(r) and d^p/dr^p RLL(r)
    % at order p = derivative
    % 
    % Input:
    %   r           (1,P)   scalar distance between points
    %   lag         (1,P)   time lag between points
    % Output:
    %   RLL         (P,1)   longitudinal velocity correlation function
    %   RNN         (P,1)   transverse velocity correlation function
    arguments
        obj         (1,1)   IsotropicGP
        ri          (1,:)   double {mustBeNonnegative} = []
        lag         (1,:)   double = 0  % time lag between points
        options.Approximate (1,1) logical = false; % use approximation
        options.Derivative (1,1) double {mustBeNonnegative, mustBeInteger} = 0; % order of derivative to evaluate
    end

    %% size of input
    P    = numel(ri);
    assert(isscalar(lag) || numel(lag)==P, ...
        'lag must be scalar or same size as ri');
    assert(all(lag==0), 'only zero time lag supported');

    %% evaluate basis functions for longitudinal and transverse
    % at required derivative order
    if options.Approximate
        % use interpolation to approximate solution
        assert(options.Derivative==0, 'derivative is not supported for approximate method');
        RLL     = interp1(obj.r_edges, obj.RLL, ri(:), 'spline', nan);
        RNN     = interp1(obj.r_edges, obj.RNN, ri(:), 'spline', nan);
        RSS     = zeros(P,1);
    else
        %% start pool
        % evaluate solution exactly using memory-efficient
        % parallel procedure. this code can run on threaded pool.
        pool    = gcp('nocreate');
        if isempty(pool)
            pool= parpool('Threads');
        end
        %% evaluate in parfor-friendly way
        RLL     = zeros(P,1);
        RNN     = zeros(P,1);
        RSS     = zeros(P,1);
        kappa   = obj.kappa;
        theta_U = obj.theta_U;
        parfor it = 1 : obj.n_kappa
            % evaluate basis function at required derivative
            [KLL, KNN] = obj.kernelBasis(ri, options.Derivative, kappa(it));
            % accumulate
            RLL = RLL + theta_U(it,:)*KLL;
            RNN = RNN + theta_U(it,:)*KNN;
        end
    end
end