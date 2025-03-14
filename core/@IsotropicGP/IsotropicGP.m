classdef IsotropicGP < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicGP
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        kappa       (1,:)   double = [];% wavenumber coordinate for basis functions
        n_kappa     (1,:)   double = 0; % number of wavenumber coordinates
        theta_U     (:,:)   double = 0; % hyperparameters for transverse correlation function of velocity

        r_edges     (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled with histogram
        rvec        (1,:)   double = [];% centers of bins
        n_r         (1,1)   double = 0; % number of bins for histogram
        RLL         (:,:)   double = [];% longitudinal correlation function pre-evaluated at r_edges
        RNN         (:,:)   double = [];% transverse correlation function pre-revaluated at r_edges

        u_var       (1,1)   double = 0; % estimate of velocity variance
        a_var       (1,1)   double = 0; % estimate of acceleration variance
        au_var      (1,1)   double = 0; % estimate of velocity-acceleration covariance
        u_var_sum   (1,1)   double = 0; % accumulator for velocity variance
        a_var_sum   (1,1)   double = 0; % accumulator for acceleration variance
        au_var_sum  (1,1)   double = 0; % accumulator for velocity-acceleration covariance
        n_var_sum   (1,1)   double = 0; % accumulator for number of samples

        r_hist      (:,:)   double = 0; % histogram for radial coordinate
        r2_sum      (:,:)   double = 0; % conditional sum for squared distance
        DLL_sum     (:,:)   double = 0; % conditional sum for longitudinal structure function
        DNN_sum     (:,:)   double = 0; % conditional sum for transverse structure function
        SLL_sum     (:,:)   double = 0; % conditional sum for longitudinal velocity sum
        SNN_sum     (:,:)   double = 0; % conditional sum for transverse velocity sum
    end

    methods
        %% constructor
        function obj = IsotropicGP(r_edges, tau, kappa)
            % default arguments
            arguments
                r_edges     (1,:)   double {mustBeNonnegative,issorted(r_edges,'strictascend')}   
                tau         (1,:)   double = 1
                kappa       (1,:)   double = []
            end

            assert(length(tau)==1,'only single time correlation is supported')
            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);

            % specify radial coordinate system for bins 
            assert(r_edges(1) == 0, 'first radial bin must be zero')
            obj.r_edges = r_edges;
            obj.rvec    = 1/2*(r_edges(2:end)+r_edges(1:end-1));
            obj.n_r     = length(obj.rvec);
            
            % define wavenumber coordinate
            obj.kappa   = kappa;
            obj.n_kappa = length(kappa);
        end

        %% sinc basis
        function basis = sincbasis(obj, r, deriv)
            arguments
                obj     (1,1) IsotropicGP
                r       (1,:)
                deriv   (1,1)
            end
            switch(deriv)
            case 0
                % MATLAB sinc(x) = sin(pi*x)/(pi*x)
                basis = sinc(obj.kappa .* r(:) / pi);
            case 1
                kr    = obj.kappa .* r(:);
                basis = (cos(kr) - sinc(kr/pi))./r(:);
                basis(r==0,:)=0;% avoid NaN at origin
            case 2
                kr    = obj.kappa .* r(:);
                basis = (-2*cos(kr) + (2-kr.^2).*sinc(kr/pi)) ./ r(:).^2;
                basis(r==0,:)=-obj.kappa.^2/3;% avoid NaN at origin
            case 3
                kr    = obj.kappa .* r(:);
                basis = obj.kappa.^3.*(-kr.*(-6+kr.^2).*cos(kr) + 3*(-2+kr.^2).*sin(kr))./kr.^4; 
                basis(r==0,:)=0;
                basis(:,obj.kappa==0)=0;
            otherwise
                error('derivative %d not implemented', deriv);
            end
        end

        %% cosine basis
        function basis = cosinebasis(obj, r, deriv)
            arguments
                obj     (1,1) IsotropicGP
                r       (1,:)
                deriv   (1,1)
            end
            % f(k,r) = cos(k*r)

            kr    = obj.kappa .* r(:);

            switch(deriv)
            case 0
                basis   = cos(kr);
            case 1
                basis   = -obj.kappa .* sin(kr);
            case 2
                basis   = -obj.kappa.^2 .* cos(kr);
            otherwise
                error('derivative %d not implemented', deriv);
            end
        end

        %% Reynolds stress
        function [uiuj, aiaj] = reynoldsStress(obj, x)
            arguments
                obj         (1,1)   IsotropicGP
                x           (3,:)   double
            end
            %% find velocity variance
            n_x         = size(x,2);
            uiuj        = repmat(shiftdim(eye(3)*obj.u_var,-1), [n_x 1 1]);
            if nargout > 1
                aiaj    = repmat(shiftdim(eye(3)*obj.a_var,-1), [n_x 1 1]);
            end
            % uiuj is of size (n_points,3,3)
        end
        
        %% addTrainingData
        function addTrainingData(obj, pos, vel, acc, ind)
            % addTrainingData(xp, up, xq, uq)
            % adds training data to build a two point correlation function
            % 
            % correlation is built from all possible pairs of points 
            %   pos{m}(:,p)   and pos{n}(:,q) 
            % and their associated features
            %   vel{m}(:,p)   and vel{n}(:,q)
            %   acc{m}(:,p)   and acc{n}(:,q)
            % at times 
            %   obj.tau(m)     and obj.tau(n)
            % where
            %   p = 1..P(m)    and q=1..P(n)
            % 
            % Input:
            %   pos    (1,:)   cell
            %       3D spatial coordinates of P scattered data points
            %       contains (3,P(m)) double arrays of coordinates
            %   vel    (1,:)   cell
            %       3D velocity data sampled at each point p and lag m
            %           (obj.lags(m), xp_t{m}(:,p))
            %   acc    (1,:)   cell
            %       3D acceleration data sampled at each point q and lag n
            %           (obj.lags(n), xp_t{n}(:,j))
            arguments
                obj     (1,1)   IsotropicGP
                pos     (1,:)   cell
                vel     (1,:)   cell
                acc     (1,:)   cell
                ind     (1,:)   cell
            end
            M       = obj.featureDimension;
            
            % pos, vel and acc must be right size
            assert(size(pos,2) == obj.featureDimension, 'pos must be a cell vector [1,%d]', M);
            assert(size(vel,2) == obj.featureDimension, 'vel must be a cell vector [1,%d]', M);
            assert(size(acc,2) == obj.featureDimension, 'acc must be a cell vector [1,%d]', M);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),acc)), 'acc must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),ind)), 'ind must be a cell array of 1 x P(m) vectors');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,pos)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,vel)), 'up_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,acc)), 'xq_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==1,ind)), 'xq_t must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), pos);
            for m = 1 : M
                assert(isequal(size(pos{m}), size(vel{m})), 'size(vel{%d}) must match size(pos{%d})', m, m);
                assert(isequal(size(pos{m}), size(acc{m})), 'size(acc{%d}) must match size(pos{%d})', m, m);
                assert(isequal(size(pos{m},2), size(ind{m},2)), 'size(ind{%d},2) must match size(pos{%d},2)', m, m);
            end

            %% add to variance estimate
            for m = 1 : M
                % exclude NaN data
                ok            = all(isfinite(vel{m}), 1) & all(isfinite(acc{m}), 1);
                obj.u_var_sum = obj.u_var_sum + sum(vel{m}(:, ok).^2, 'all')/3;
                obj.a_var_sum = obj.a_var_sum + sum(acc{m}(:, ok).^2, 'all')/3;
                obj.au_var_sum= obj.au_var_sum+ sum(vel{m}(:, ok).*acc{m}(:, ok), 'all')/3;
                obj.n_var_sum = obj.n_var_sum + nnz(ok);
            end

            %% evaluate all particle pairs from provided data in histogram
            r_edges             = obj.r_edges;
            n_r                 = obj.n_r;
            r_hist              = zeros(obj.n_r, obj.n_covar);
            r2_sum              = zeros(obj.n_r, obj.n_covar);
            DLL_sum             = zeros(obj.n_r, obj.n_covar);
            DNN_sum             = zeros(obj.n_r, obj.n_covar);
            SLL_sum             = zeros(obj.n_r, obj.n_covar);
            SNN_sum             = zeros(obj.n_r, obj.n_covar);
            
            done                = false(M,M);
            for m = 1 : M
                for n = 1 : M
                    %% avoid duplicating effort
                    if done(m,n)
                        continue;
                    end
                    ip              = obj.pairmap(m,n);

                    %% accumulate in chunks to control memory usage
                    maxpairs        = 5e3;
                    prange          = 1 : P(m);
                    chunksize       = ceil(maxpairs/P(n));
                    n_chunks        = ceil(P(m) / chunksize);
                    chunksize       = chunksize*ones(1,n_chunks);
                    chunksize(end)  = P(m) - sum(chunksize(1:end-1));
                    prange          = mat2cell(prange, 1, chunksize);

                    for chunk = 1 : n_chunks
                        %% exhaustively index all particle pairs
                        [pp,qq]     = ndgrid(prange{chunk}, 1:P(n));
                        pp          = pp(:);
                        qq          = qq(:);
                        % exclude the self contribution, since this
                        % biases statistics due to Lagrangian correlation
                        % and measurement noise
                        ok          = (ind{m}(pp) ~= ind{n}(qq));% | (m==n);
                        % exclude NaN and Inf data
                        okpp        = all(isfinite(pos{m}(:,pp)),1) & all(isfinite(vel{m}(:,pp)),1) & all(isfinite(acc{m}(:,pp)), 1);
                        okqq        = all(isfinite(pos{n}(:,qq)),1) & all(isfinite(vel{n}(:,qq)),1) & all(isfinite(acc{n}(:,qq)), 1);
                        ok          = ok & okpp & okqq;
                        % select only valid pairs
                        pp          = pp(ok,1);
                        qq          = qq(ok,1);
                        n_pairs     = numel(pp);

                        %% evaluate pairwise displacement
                        % unit vector of displacement
                        delta_pq    = pos{n}(:,qq) - pos{m}(:,pp);
                        r2          = dot(delta_pq, delta_pq, 1);
                        r           = sqrt(r2);
                        rhat        = delta_pq ./ r;
                        assert(all(r>0), 'expected no pairs to coincide');

                        %% velocity sum and difference for each pair
                        DeltaU      = vel{m}(:, pp) - vel{n}(:,qq);
                        SigmaU      = vel{m}(:, pp) + vel{n}(:,qq);

                        % project onto longitudinal and transverse components
                        DLL         = dot(rhat, DeltaU, 1).^2;
                        DNN         = 1/2*(dot(DeltaU, DeltaU, 1) - DLL);
                        SLL         = dot(rhat, SigmaU, 1).^2;
                        SNN         = 1/2*(dot(SigmaU, SigmaU, 1) - SLL);
                        
                        %% accumulate in histogram
                        [r_hist_tau, ~, bin] = histcounts(r, r_edges);
                        ok           = bin >= 1 & bin <= n_r;
                        DLL_sum(:,ip)= DLL_sum(:,ip) + accumarray(bin(1,ok)', DLL(1,ok)', [n_r 1]);
                        DNN_sum(:,ip)= DNN_sum(:,ip) + accumarray(bin(1,ok)', DNN(1,ok)', [n_r 1]);
                        SLL_sum(:,ip)= SLL_sum(:,ip) + accumarray(bin(1,ok)', SLL(1,ok)', [n_r 1]);
                        SNN_sum(:,ip)= SNN_sum(:,ip) + accumarray(bin(1,ok)', SNN(1,ok)', [n_r 1]);
                        r2_sum(:,ip) =  r2_sum(:,ip) + accumarray(bin(1,ok)',  r2(1,ok)', [n_r 1]);
                        r_hist(:,ip) = r_hist(:,ip) + r_hist_tau(:);
                    end
                end
            end

            %% accumulate in object
            obj.r_hist  = obj.r_hist        + r_hist; %#ok<*PROPLC> 
            obj.r2_sum  = obj.r2_sum        + r2_sum;
            obj.DLL_sum = obj.DLL_sum       + DLL_sum;
            obj.DNN_sum = obj.DNN_sum       + DNN_sum;
            obj.SLL_sum = obj.SLL_sum       + SLL_sum;
            obj.SNN_sum = obj.SNN_sum       + SNN_sum;
        end

        %% accumulate training data
        function accumulate(obj, correlation)
            % accumulate(correlation)
            % 
            % accumulate data from another two-point correlation model
            % is equivalent to performing addTrainingData with the data
            % used to train the correlation model <correlation>
            %
            % Input:
            %   correlation     (1,1)   IsotropicTwoPointCorrelation
            arguments
                obj         (1,1) IsotropicGP
                correlation (1,1) IsotropicGP
            end
            assert(isequal(obj.splineorder, obj.splineorder), 'order of spline must match');
            assert(isequal(obj.rvec, obj.rvec), 'radial coordinate must match');
            assert(isequal(obj.knots, obj.knots), 'knot points must match');
            assert(isequal(obj.n_covar, obj.n_covar), 'number of features/correlation functions must match');

            obj.u_var_sum   = obj.u_var_sum     + correlation.u_var_sum;
            obj.a_var_sum   = obj.a_var_sum     + correlation.a_var_sum;
            obj.au_var_sum  = obj.au_var_sum    + correlation.au_var_sum;
            obj.n_var_sum   = obj.n_var_sum     + correlation.n_var_sum;

            obj.r_hist      = obj.r_hist        + correlation.r_hist;
            obj.r2_sum      = obj.r2_sum        + correlation.r2_sum;
            obj.DLL_sum     = obj.DLL_sum       + correlation.DLL_sum;
            obj.DNN_sum     = obj.DNN_sum       + correlation.DNN_sum;
            obj.SLL_sum     = obj.SLL_sum       + correlation.SLL_sum;
            obj.SNN_sum     = obj.SNN_sum       + correlation.SNN_sum;
        end

        %% apply stationarity constraint
        function makeStationary(obj)
            error('not implemented')
        end

        %% assign correlation function from reference data
        function assign(obj, rvec, RLL, RNN, m, n)
            % assign(RLL, RNN, m, n)
            % 
            % assign two-point correlation function to specified data
            % Input:
            %   rvec        (1,n_r) location of where structure functions are evaluated
            %   RLL         (1,n_r) longitudinal correlation function
            %   RNN         (1,n_r) transverse correlation function
            %   m           (1,1)   index of first timestep
            %   n           (1,1)   index of second timestep
            arguments
                obj     (1,1)       IsotropicGP
                rvec    (1,:)       double
                RLL     (1,:)       double
                RNN     (1,:)       double
                m       (1,1)       double {mustBePositive,mustBeInteger}
                n       (1,1)       double {mustBePositive,mustBeInteger}
            end
            assert(length(RLL) == obj.n_r, 'longitudinal correlation function RLL must be (1,%d)', obj.n_r);
            assert(length(RNN) == obj.n_r, 'transverse correlation function RNN must be (1,%d)', obj.n_r);
            assert(m <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', n, obj.featureDimension);

            %% get index of correlation function
            ip          = obj.pairmap(m,n);

            %% evaluate longitudinal and transverse basis
            KLL         = obj.sincbasis(rvec, 0); % n_r x n_theta
            KNN         = 1/2*(KLL + obj.cosinebasis(rvec,0)); % n_r x n_theta
            
            %% solve for the hyperparameters with least squares optimisation
            % subject to the condition that theta>0
            % residual  = (RLL - KLL*theta)^2 + 2*(RNN + KNN*theta)^2
            assert(obj.n_covar==1,'only single time correlation supported')
            % solve
            obj.theta_U = lsqnonneg([KLL; KNN; KNN], [RLL(:) RNN(:) RNN(:)]);
        end

        %% fit correlation function to training data
        function fit(obj)
            % fit(solenoidal)
            %
            % fit correlation function to training data
            %
            % Input:
            arguments
                obj         (1,1)   IsotropicGP
            end

            %% fit variance
            obj.u_var       = obj.u_var_sum / obj.n_var_sum;
            obj.a_var       = obj.a_var_sum / obj.n_var_sum;
            obj.au_var      = obj.au_var_sum/ obj.n_var_sum;

            %% solve optimisation
            % solver options
            options     = optimoptions('fmincon',...
                'MaxIterations', 1e5, ... 
                'MaxFunctionEvaluations', 1e6,...
                'Algorithm', 'interior-point', ...
                'SpecifyObjectiveGradient', true, ...
                'EnableFeasibilityMode', false,...
                'ConstraintTolerance', 1e-6, ...
                'Display', 'final-detailed');
            % initial guess: uniform spectrum with small noise
            theta0          = obj.u_var/obj.n_kappa * ones(obj.n_kappa,1);
            sigma0          = obj.u_var*1e-4;
            sigma_lb        = obj.u_var*1e-6;% lower bound on noise
            theta0star      = [sigma0; theta0];
            % solve optimisaiton for non-negative theta*
            objective       = @(x) obj.fitLogLikelihood(x);
            thetastar       = fmincon(objective, theta0star, [], [], [], [], [sigma_lb; zeros(obj.n_kappa,1)], [], [], options);
            noiseVariance   = thetastar(1);
            theta           = thetastar(2:end);

            %% evaluate
            [obj.RLL, obj.RNN] = obj.correlation(obj.r_edges);
            
            %% save
            obj.theta_U     = theta(:);
            obj.noiseVariance= noiseVariance;
        end

        % define a function which evaluates the model log likelihood of
        % observations given data
        function [f, grad] = fitLogLikelihood(obj, theta_star)
            %% evaluate kernel 
            RLL_kernel  = obj.sincbasis(obj.rvec, 0); % basis for RLL(r), n_r x n_kappa
            RNN_kernel  = 1/2*(RLL_kernel + obj.cosinebasis(obj.rvec,0));% basis for RNN(r), n_r x n_kappa
            % add in kernel hyperparameter for noise at r==0
            % theta* = [sigmasq; theta]
            RLL_kernel  = [zeros(obj.n_r,1) RLL_kernel];
            RNN_kernel  = [zeros(obj.n_r,1) RNN_kernel];
            % kernel to evaluate DLL, DNN, SLL and SNN at rvec,
            % as a function of hyperparameters theta*
            % these functions should always be positive...
            DLL_kernel  = 2*(1 - RLL_kernel);
            DNN_kernel  = 2*(1 - RNN_kernel);
            SLL_kernel  = 2*(1 + RLL_kernel);
            SNN_kernel  = 2*(1 + RNN_kernel);

            %% evaluate contribution to log likelihood in sum
            DLL_r       = DLL_kernel * theta_star;
            DNN_r       = DNN_kernel * theta_star;
            SLL_r       = SLL_kernel * theta_star;
            SNN_r       = SNN_kernel * theta_star;

            % evaluate log likelihood
            f           =   obj.DLL_sum ./ DLL_r ...
                        +   obj.SLL_sum ./ SLL_r ...
                        +   obj.r_hist .* log(DLL_r .* SLL_r) ...
                        + 2*obj.DNN_sum ./ DNN_r ...
                        + 2*obj.SNN_sum ./ SNN_r ...
                        + 2*obj.r_hist .* log(DNN_r .* SNN_r);
            f           = sum(f,1);
            
            % evaluate gradient with respect to theta*
            grad        =   (obj.r_hist - obj.DLL_sum ./ DLL_r) .* DLL_kernel ./ DLL_r ...
                        +   (obj.r_hist - obj.SLL_sum ./ SLL_r) .* SLL_kernel ./ SLL_r ...
                        + 2*(obj.r_hist - obj.DNN_sum ./ DNN_r) .* DNN_kernel ./ DNN_r ...
                        + 2*(obj.r_hist - obj.SNN_sum ./ SNN_r) .* SNN_kernel ./ SNN_r;
            grad        = sum(grad,1);
            grad        = grad(:);
        end

        %% variance
        function u_var = variance(obj, x)
            % variance(x)
            % 
            % Evaluate the single-point variance R(x, x) 
            %
            % Input:
            %   x       (3,P)   3D spatial coordinates of P points 
            % Output:
            %   R       (3,P)   variance of velocity at each x
            arguments
                obj     (1,1) IsotropicGP
                x       (3,:) double
            end
            P           = size(x, 2);       
            u_var       = ones(3,P) * sum(obj.theta_U);
        end

        %% correlation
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
                % evaluate solution exactly
                KLL     = obj.sincbasis(ri, derivative);
                KNN     = 1/2*(KLL + obj.cosinebasis(ri, derivative));
                RLL     = KLL * obj.theta_U(:,ipairs);
                RNN     = KNN * obj.theta_U(:,ipairs);
                RSS     = zeros(n_ri,npairs);
            end
        end

        %% covariance tensor
        function R_mnpq = covarianceTensor(obj, xp, xq, m, n, options)
            % covarianceTensor(xp, xq, m, n)
            % 
            % Evaluate the two-point covariance R(xp, xq) for
            % all pairs of data points xp and xq
            %
            % Input:
            %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
            %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
            %   m       (1,1)   time lag for first set of feature points
            %   n       (1,1)   time lag for second set of feature points
            % Output:
            %   R       (3,P,3,Q) covariance between velocity tensors
            arguments
                obj     (1,1) IsotropicGP
                xp      (3,:) double
                xq      (3,:) double
                m       (1,1) double {mustBePositive,mustBeInteger} = 1
                n       (1,1) double {mustBePositive,mustBeInteger} = 1
                options.Derivative (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
                options.Property    (1,:) = 'UU' % 
                options.Approximate (1,1) = false; % use approximate calculation?
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);

            %% evaluate pairwise displacement
            % unit vector of displacement
            %delta_pq    = xp(:,pp) - xq(:,qq);
            % 30/08/2024 flip sign? check later...
            delta_pq    = reshape(xq, [3 1 Q]) - xp;%xp - reshape(xq, [3 1 Q]);
            delta_pq    = delta_pq(:,:);
            r           = sqrt(sum(delta_pq.^2,1));
            rhat        = delta_pq ./ r;
            clear delta_pq;
            rhat(:,r==0)= 0; % fix divide by zero error at r=0
            rhat        = reshape(rhat, [3 P 1 Q]);
            rirj        = rhat .* permute(rhat, [3 2 1 4]);%(3,P,3,Q)
            delta_ij    = reshape(eye(3), [3 1 3 1]);

            %% evaluate correlation
            deriv       = options.Derivative;
            derivorder  = sum(deriv);
            switch derivorder
            case 0
                [RLL, RNN]  = obj.correlation(r, 0, m, n, 'Property', options.Property, 'Approximate', options.Approximate);
                RLL         = reshape(RLL, [1 P 1 Q]);
                RNN         = reshape(RNN, [1 P 1 Q]);
                R_mnpq      = rirj .* (RLL-RNN) + delta_ij .* RNN;
            case 1
                error('TODO: fix ordering');
                % get direction of unit vector r projected in gradient direction e_k
                e_k         = deriv(1:3) - deriv(4:6);% see definition of delta_pq
                rkek        = sum(e_k(:) .* rhat, 1);
                eirj        = e_k(:) .* reshape(rhat, [1 3 P Q]);
                riej        = permute(eirj, [2 1 3 4]);
                % correlation function and its derivatives
                [RLL, RNN]  = obj.correlation(r, 0, m, n);
                [dRLL,dRNN] = obj.correlation(r, 1, m, n);
                % reshape
                RLL         = reshape(RLL(:)./r(:), [1 1 P Q]);% note divide by r here
                RNN         = reshape(RNN(:)./r(:), [1 1 P Q]);
                dRLL        = reshape(dRLL, [1 1 P Q]);
                dRNN        = reshape(dRNN, [1 1 P Q]);
                rkek        = reshape(rkek, [1 1 P Q]);
                % evaluate correlation
                R_mnpq      = eye(3).*dRNN.*rkek ...
                            + (dRLL-dRNN - 2*(RLL-RNN)).*rirj.*rkek ...
                            + (RLL-RNN).*(eirj + riej);
                % correlation must vanish at r=0
                R_mnpq(:,:,r==0)=0;
                % reorder to (3,P,3,Q) covariance between data tensors
                R_mnpq      = permute(R_mnpq, [1 3 2 4]);
            otherwise
                error('spatial derivative of order %d or higher not implemented', derivorder);
            end
        end
        
        %% reduce feature dimension
        function ret = reduceFeatures(obj, featureIndex)
            % reduceFeatures(featureIndex)
            % 
            % return a duplicate IsotropicGP object
            % with features in the feature tensor specified by featureIndex
            %
            % i.e. 3 x M feature tensor is feature_{ij}
            % is reduced to 3 x M' where
            %   j = featureIndex
            %   M'= length(featureIndex)
            arguments
                obj             (1,1)   IsotropicGP
                featureIndex    (1,:)   double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(featureIndex >= 1 & featureIndex <= obj.featureDimension), 'feature index outside of range [1,%d]', obj.featureDimension);
            tauprime        = obj.tau(featureIndex);
            ret             = IsotropicGP(obj.rvec, tauprime);
            [~,mapping]     = ismember(ret.lags, obj.lags);
            % map data
            ret.theta_U     = obj.theta_U(:, mapping);
            ret.r_hist      = obj.r_hist(:, mapping);
            ret.r2_sum      = obj.r2_sum(:, mapping);
            ret.DLL_sum     = obj.DLL_sum(:, mapping);
            ret.DNN_sum     = obj.DNN_sum(:, mapping);
            ret.SLL_sum     = obj.SLL_sum(:, mapping);
            ret.SNN_sum     = obj.SNN_sum(:, mapping);
            ret.u_var       = obj.u_var;
            ret.a_var       = obj.a_var;
            ret.au_var      = obj.au_var;
            ret.u_var_sum   = obj.u_var_sum;
            ret.a_var_sum   = obj.a_var_sum;
            ret.au_var_sum  = obj.au_var_sum;
            ret.n_var_sum   = obj.n_var_sum;
        end
    end
end