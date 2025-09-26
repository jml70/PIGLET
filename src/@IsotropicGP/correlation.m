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
        % evaluate solution exactly using memory-efficient
        % parallel procedure
        RLL     = zeros(P,1);
        RNN     = zeros(P,1);
        RSS     = zeros(P,1);
        kappa   = obj.kappa;
        theta_U = obj.theta_U;
        parfor it = 1 : obj.n_kappa
            kr      = kappa(it)*ri(:);
            % choice of basis function depends on derivative
            KLL     = 0;
            KNN     = 0;
            switch(options.Derivative)
            case 0
                KLL = sinc(kr/pi);
                KNN = 1/2*(KLL + cos(kr));
            case 1
                KLL = (cos(kr) - sinc(kr/pi))./ri(:);
                KLL(ri==0)=0;% avoid NaN at origin
                KNN = -kappa(it)*sin(kr);
            case 2
                KLL = (-2*cos(kr) + (2-kr.^2).*sinc(kr/pi)) ./ ri(:).^2;
                KLL(ri==0)=-kappa(it).^2/3;% avoid NaN at origin
                KNN = -kappa(it)^2*cos(kr);
            otherwise
                error('derivative order %d not supported', options.Derivative);
            end
            % accumulate
            RLL = RLL + theta_U(it,:)*KLL;
            RNN = RNN + theta_U(it,:)*KNN;
        end
    end
end