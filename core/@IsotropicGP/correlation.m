function [RLL, RNN, RSS] = correlation(obj, ri, derivative, m, n, options)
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
    %   r           (1,n_r)   scalar distance between points
    %   derivative  (1,1)     order of derivative to take (=0)
    %   m           (1,1)     index of first  feature to correlate
    %   n           (1,1)     index of second feature to correlate
    % Output:
    %   RLL         (n_r,obj.n_covar) longitudinal velocity correlation function
    %   RNN         (n_r,obj.n_covar) transverse   velocity correlation function
    arguments
        obj         (1,1)   IsotropicGP
        ri          (1,:)   double {mustBeNonnegative} = []
        derivative  (1,1)   double {mustBeNonnegative,mustBeInteger} = 0
        m           (1,:)   double {mustBePositive,mustBeInteger} = [];
        n           (1,:)   double {mustBePositive,mustBeInteger} = [];
        options.Property    (1,:)   = 'UU';
        options.Approximate (1,1) logical = false; % use approximation
    end
    assert(isequal(options.Property,'UU'), 'only velocity-velocity correlation is supported');

    %% size of input
    n_ri    = numel(ri);
    if isempty(m) || isempty(n)
        ipairs  = 1 : obj.n_covar;
    else
        ipairs  = obj.correlationIndex(m, n);
    end
    npairs  = length(ipairs);            

    %% evaluate basis functions for longitudinal and transverse
    % at required derivative order
    if options.Approximate
        % use interpolation to approximate solution
        assert(derivative==0);
        assert(npairs==1);
        RLL     = interp1(obj.r_edges, obj.RLL, ri(:), 'spline', nan);
        RNN     = interp1(obj.r_edges, obj.RNN, ri(:), 'spline', nan);
        RSS     = zeros(n_ri,1);
    else
        % evaluate solution exactly using memory-efficient
        % parallel procedure
        RLL     = zeros(n_ri,npairs);
        RNN     = zeros(n_ri,npairs);
        RSS     = zeros(n_ri,npairs);
        kappa   = obj.kappa;
        theta_U = obj.theta_U(:,ipairs);
        parfor it = 1 : obj.n_kappa
            kr      = kappa(it)*ri(:);
            % choice of basis function depends on derivative
            KLL     = nan;
            KNN     = nan;
            switch(derivative)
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
                error('derivative order %d not supported', derivative);
            end
            % accumulate
            RLL = RLL + theta_U(it,:)*KLL;
            RNN = RNN + theta_U(it,:)*KNN;
        end
        %KLL     = obj.sincbasis(ri, derivative);
        %KNN     = 1/2*(KLL + obj.cosinebasis(ri, derivative));
        %RLL     = KLL * obj.theta_U(:,ipairs);
        %RNN     = KNN * obj.theta_U(:,ipairs);
        %RSS     = zeros(n_ri,npairs);
    end
end