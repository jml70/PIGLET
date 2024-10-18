classdef IsotropicTwoPointCorrelation < TwoPointCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicTwoPointCorrelation
    % extends TwoPointCorrelation
    % 
    % a class to construct a two point correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        rvec        (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled
        n_r         (1,1)   double = 0; % number of break points
        alpha       (:,2,:) double = [];% spline coefficients for basis functions
        CtC         (:,:)   double = [];% LHS of least squares fit
        CtU         (:,2,:) double = [];% RHS of least squares fit
    end

    methods
        %% constructor
        function obj = IsotropicTwoPointCorrelation(rvec, featureDimension)
            % default arguments
            arguments
                rvec                (1,:)   double {mustBeNonnegative}   
                featureDimension    (1,1)   double {mustBePositive,mustBeInteger} = 1
            end

            % base class constructor
            obj = obj@TwoPointCorrelation(3, featureDimension);
            % specify radial coordinate system
            assert(rvec(1) == 0, 'first radial coordinate must be zero')
            obj.rvec = rvec;
            obj.n_r  = length(rvec);
            % define knot vector for spline basis
            k           = obj.splineorder+1;
            obj.knots   = {augknt(rvec,k)};
            % number of spline basis functions
            obj.n_basis= length(obj.knots{1}) - k; 
            obj.CtC     = zeros(obj.n_basis);
            % number of isotropic correlation / covariance functions
            % always even: 
            % there are M(M+1)/2 pairs of feature vectors
            % there are longitudinal/transverse correlations for each pair
            M           = featureDimension;
            obj.n_covar = M*(M+1)/2;
            [m,n]       = ndgrid(1:M, 1:M);
            obj.pairs   = unique(sort([m(:) n(:)], 2, 'ascend'), 'rows');
            obj.CtU     = zeros(obj.n_basis, 2, obj.n_covar);
            pairmap     = sparse(obj.pairs(:,1), obj.pairs(:,2), 1:obj.n_covar, M, M);
            obj.pairmap = full(pairmap + triu(pairmap,1).');
        end

        %% addTrainingData
        function addTrainingData(obj, xp, up, xq, uq)
            % addTrainingData(xp, up, xq, uq)
            % adds training data to build a two point correlation function
            % 
            % correlation is built from all possible pairs p = 1..P, q=1..Q
            % of points xp(:,p)   and xq(:,q) and their associated features
            %           uq(:,:,p) and uq(:,:q)
            %
            % Input:
            %   xp  (3,:)   3D spatial coordinates of P scattered data points
            %   up  (3,:,:) 3xM tensor of feature data sampled at each point
            %   xq  (3,:)   3D spatial coordinates of Q scattered data points
            %   uq  (3,:,:) 3xM tensor of feature data sampled at each point
            
            % do argument validation in superclass
            addTrainingData@TwoPointCorrelation(obj, xp, up, xq, uq);
            P           = size(xp, 2);
            Q           = size(xq, 2);

            %% exhaustively index all particle pairs
            [pp,qq]     = ndgrid(1:P, 1:Q);
            pp          = pp(:);
            qq          = qq(:);
            n_pairs     = numel(pp);

            %% evaluate pairwise displacement
            % unit vector of displacement
            delta_pq    = xp(:,pp) - xq(:,qq);
            r           = sqrt(sum(delta_pq.^2,1));
            rhat        = delta_pq ./ r;
            r0          = r == 0;
            clear delta_pq;

            %% evaluate spline basis functions
            B0_r        = obj.splinebasis(r);
            obj.CtC     = obj.CtC + sparse(B0_r.' * B0_r);
            
            %% evaluate tensor components
            for ip = 1 : obj.n_covar
                %% tensor indices
                m           = obj.pairs(ip,1);
                n           = obj.pairs(ip,2);

                %% get vector components a, a', b, b'
                % we evaluate the two-point correlation tensor
                % Rij(x, x') = 1/2 <a_i(x)b_j(x') + a_i(x')b_j(x)>
                % where
                %   x <=> x_p  and x' <=> x_q
                %   a = a(x_p), a' = a(x_q)
                %   b = b(x_p), b' = b(x_q)
                a_p         = reshape(up(:, m, pp), [3 n_pairs]);
                b_p         = reshape(up(:, n, pp), [3 n_pairs]);
                a_q         = reshape(uq(:, m, qq), [3 n_pairs]);
                b_q         = reshape(uq(:, n, qq), [3 n_pairs]);

                %% projection onto longitudinal and transverse autocorrelation function
                R_ii        = 1/2*( dot(a_p, b_q, 1) + dot(b_p, a_q, 1));
                R_LL        = 1/2*( dot(a_p, rhat, 1).*dot(b_q, rhat, 1) + dot(b_p, rhat, 1).*dot(a_q, rhat, 1) );
                R_LL(r0)    = R_ii(r0)/3; % isotropic relation
                R_NN        = 1/2*(R_ii - R_LL);

                %% accumulation in 
                obj.CtU(:,1,ip) = obj.CtU(:,1,ip) + B0_r.' * R_LL(:);
                obj.CtU(:,2,ip) = obj.CtU(:,2,ip) + B0_r.' * R_NN(:);
            end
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
                obj         (1,1) IsotropicTwoPointCorrelation
                correlation (1,1) IsotropicTwoPointCorrelation
            end
            assert(isequal(obj.splineorder, correlation.splineorder), 'order of spline must match');
            assert(isequal(obj.rvec, correlation.rvec), 'radial coordinate must match');
            assert(isequal(obj.knots, correlation.knots), 'knot points must match');
            assert(isequal(obj.n_covar, correlation.n_covar), 'number of features/correlation functions must match');

            obj.CtC     = obj.CtC + correlation.CtC;
            obj.CtU     = obj.CtU + correlation.CtU;
        end
        
        %% fit correlation function to training data
        function fit(obj, lambda, solenoidal, xperiodic)
            % fit(solenoidal)
            %
            % fit correlation function to training data
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            %   solenoidal  (1,1)   logical
            %       flag indicating whether solenoidal relationships
            %       between longitudinal/transverse correlations should be
            %       enforced
            %   xperiodic   (1,:)   optional argument for enforcing
            %   positive definite fourier transform
            arguments
                obj         (1,1)   IsotropicTwoPointCorrelation
                lambda      (1,1)   double {mustBeNonnegative} = 0
                solenoidal  (1,1)   logical = false
                xperiodic   (1,:)   double = []
            end

            if isempty(xperiodic)
                xperiodic   = obj.rvec;
            end

            obj.alpha = zeros(obj.n_basis, 2, obj.n_covar);
            % solve for autocorrelation pairs first
            % then solve for cross-correlation, since this uses
            % autocorrelation data
            [~,ip_order]= sort(obj.pairs(:,1) == obj.pairs(:,2),'descend');

            for c = ip_order(:)'
                %% set up linear system
                % simultaneously solve the system of equations
                % CtC * alpha_LL = Ct_RLL
                % CtC * alpha_NN = Ct_RNN
                % subject to linear constraints 
                m           = obj.pairs(c, 1);
                n           = obj.pairs(c, 2);
                Ct_RLL      = obj.CtU(:, 1, c);
                Ct_RNN      = obj.CtU(:, 2, c);
                % evaluate smoothing spline regularisation
                B0_r        = obj.splinebasis(obj.rvec, 0);
                B1_r        = obj.splinebasis(obj.rvec, 1);
                B2_r        = obj.splinebasis(obj.rvec, 2);
                integrand   = diff(B2_r, 1, 1);
                Gamma       = zeros(obj.n_basis, obj.n_basis);
                for i = 1 : obj.n_basis
                    for j = 1 : obj.n_basis
                        Gamma(i,j) = sum(integrand(:,i).*integrand(:,j));
                    end
                end
                Gamma       = lambda * squeeze(Gamma);

                % we solve the coefficients for longitudinal and transverse
                % functions simultaneously
                %   Sigma * alpha = y
                % alpha_LL = alpha(1:obj.n_basis,1)
                % alpha_NN = alpha(obj.n_basis+1:end,1)
                Sigma       = obj.CtC + Gamma;
                Sigma       = [Sigma zeros(size(Sigma)); zeros(size(Sigma)) Sigma]; %#ok<AGROW> 
                y           = [Ct_RLL; Ct_RNN];

                %% define linear constraint on gradient at r = 0
                % gradient constraint at r = 0,
                % dRLL/dr = 0, d3RLL/dr = 0
                % dRNN/dr = 0, d3RLL/dr = 0
                A_grad      = [obj.splinebasis(0, 1); obj.splinebasis(0, 3)];
                A_grad      = [A_grad, A_grad*0; A_grad*0, A_grad]; %#ok<AGROW> 
                b_grad      = [0; 0; 0; 0];

                %% define positive definite correlation constraint
                % cosine transform of autocorrelation function must have
                % positive coefficients. cross-correlation functions must
                % be bounded 

                % define operator R_x = A_Rx * alpha
                % for a set of points 
                %   x = obj.rvec(1:end, end-1:-1:2)
                %A_Rx        = B0_r([1:obj.n_r, obj.n_r-1:-1:2], :);
                A_Rx        = obj.splinebasis(xperiodic, 0);
                A_Rx        = A_Rx([1:end,end-1:-1:2], :);
                % convolution matrix for fourier transform
                % extract only real (cosine) component, since
                %   fft(x([1:end, end-1:-1:1]) is real
                n_x         = size(A_Rx,1); % n_x always even
                A_PSD       = real(dftmtx(n_x)) * A_Rx;

                if m == n
                    % autocorrelation function must have positive definite
                    % spectrum which is monotonic decreasing
                    %   E(k) = fft(R(x)) >= 0
                    % and E(k1) <= E(k2) for k1 > k2
                    %
                    % construct linear constraint A*alpha <= b
                    % DA_PSD*alpha = E(k+1) - E(k) <= 0
                    %  A_PSD*alpha = E(k) >= 0
                    % difference between fourier coefficients
                    DA_PSD      = A_PSD(2:n_x/2+1,:) - A_PSD(1:n_x/2,:);
                    % define linear constraint A*alpha <= b
                    A           = [-A_PSD, 0*A_PSD; 0*A_PSD, -A_PSD; DA_PSD, 0*DA_PSD];
                    b           = zeros(size(A,1),1);
                else
                    % cross-correlation function spectrum is bounded by
                    % autocorrelation spectrum
                    %   |E_12(k)| <= sqrt(E_11(k) E_22(k))
                    PSD_RmmLL   = A_PSD*obj.alpha(:,1,m);
                    PSD_RmmNN   = A_PSD*obj.alpha(:,2,m);
                    PSD_RnnLL   = A_PSD*obj.alpha(:,1,n);
                    PSD_RnnNN   = A_PSD*obj.alpha(:,2,n);
                    % obtain upper bound for copectrum
                    CS_LL_ub    = sqrt(max(0, PSD_RmmLL .* PSD_RnnLL));
                    CS_NN_ub    = sqrt(max(0, PSD_RmmNN .* PSD_RnnNN));
                    % write linear constraint A*alpha <= b for cospectrum
                    A           = [A_PSD, 0*A_PSD; -A_PSD, 0*A_PSD; 0*A_PSD, A_PSD; 0*A_PSD, -A_PSD];
                    b           = [CS_LL_ub; CS_LL_ub; CS_NN_ub; CS_NN_ub];
                end

                %% define solenoidal constraint
                % RLL + 1/2 * r * dRLL/dr - RNN = 0
                A_solenoidal= zeros(0, obj.n_basis*2);
                b_solenoidal= [];
                if solenoidal
                    A_solenoidal = [B0_r + 0.5 * obj.rvec(:) .* B1_r, -B0_r];
                    b_solenoidal = zeros(obj.n_r, 1);
                    % disapply constraint at last data point
                    %A_solenoidal = A_solenoidal(1:end-1,:);
                    %b_solenoidal = b_solenoidal(1:end-1,:);
                end

                %% combine constraints
                A_eq        = [A_grad; A_solenoidal];
                b_eq        = [b_grad; b_solenoidal];

                %% solve system subject to equality constraint
                options     = optimoptions('lsqlin',...
                    'MaxIterations', 1e6, ... 
                    'Algorithm', 'active-set', ...
                    'Display', 'final');
                alpha0      = Sigma \ y;
                alpha_LLNN  = lsqlin(Sigma, y, A, b, A_eq, b_eq, [], [], alpha0, options);
                alpha_LL    = alpha_LLNN(1:obj.n_basis, 1);
                alpha_NN    = alpha_LLNN(obj.n_basis+1:end, 1);
                %alpha_LL    = lsqlin(Sigma, Ct_RLL, [], [], B1_r0(2,:), 0, [], [], [], options);
                %alpha_NN    = lsqlin(Sigma, Ct_RNN, [], [], B1_r0(2,:), 0, [], [], [], options);
                % store 
                obj.alpha(:,1,c) = alpha_LL;
                obj.alpha(:,2,c) = alpha_NN;
            end
        end

        %% correlation function spline
        function [RLL, RNN] = spline(obj, m, n)
            % [RLL, RNN] = spline(m, n)
            %
            % Evaluate spline for feature tensor at index m,n
            arguments
                obj     (1,1)   IsotropicTwoPointCorrelation
                m       (1,1)   {mustBePositive,mustBeInteger}
                n       (1,1)   {mustBePositive,mustBeInteger}
            end
            ip      = obj.correlationIndex(m, n);
            alpha_LL= obj.alpha(:, 1, ip);
            alpha_NN= obj.alpha(:, 2, ip);
            RLL     = spmak(obj.knots{1}, alpha_LL(:));
            RNN     = spmak(obj.knots{1}, alpha_NN(:));
        end

        %% correlation
        function [RLL, RNN] = correlation(obj, ri, derivative, m, n)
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
            %   RLL         (n_r,obj.n_covar) longitudinal correlation function
            %   RNN         (n_r,obj.n_covar) transverse   correlation function
            arguments
                obj         (1,1)   IsotropicTwoPointCorrelation
                ri          (1,:)   double {mustBeNonnegative} = []
                derivative  (1,1)   double {mustBeNonnegative,mustBeInteger} = 0
                m           (1,:)   double {mustBePositive,mustBeInteger} = [];
                n           (1,:)   double {mustBePositive,mustBeInteger} = [];
            end
            assert(derivative <= obj.splineorder, 'derivative must be less than order of spline (=%d)', obj.splineorder);

            %% size of input
            n_ri    = numel(ri);
            ri      = ri(:);
            
            if isempty(m) || isempty(n)
                ipairs  = 1 : obj.n_covar;
            else
                ipairs  = obj.correlationIndex(m, n);
            end
            npairs  = length(ipairs);
            RLL     = zeros(n_ri,npairs);
            RNN     = zeros(n_ri,npairs);

            %% evaluate spline basis functions
            % at required derivative order
            Bn_r    = obj.splinebasis(ri, derivative);

            %% evaluate spline fit
            for n = 1 : npairs
                ip = ipairs(n);
                RLL(:,n) = Bn_r * obj.alpha(:,1,ip);
                RNN(:,n) = Bn_r * obj.alpha(:,2,ip);
            end
        end

        %% covariance tensor
        function R_impjnq = covarianceTensor(obj, xp, xq, mrange, nrange)
            % covarianceTensor(xp, xq, m, n)
            % 
            % Evaluate the two-point covariance R(xp, xq) for
            % all pairs of data points xp and xq
            %
            % Input:
            %   xp      (3,P)   3D spatial coordinates of P points
            %   xq      (3,Q)   3D spatial coordinates of Q points
            %   m       (1,:)   feature indices for xp to correlate = 1:M
            %   n       (1,:)   feature indices for xq to correlate = 1:M
            % Output:
            %   R       (3,M,P,3,M,Q) covariance between data tensors
            arguments
                obj     (1,1) IsotropicTwoPointCorrelation
                xp      (3,:) double
                xq      (3,:) double
                mrange  (1,:) double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension;
                nrange  (1,:) double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension;
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            n_M         = length(mrange);
            n_N         = length(nrange);
            
            %% exhaustively index all particle pairs
            [pp,qq]     = ndgrid(1:P, 1:Q);
            pp          = pp(:);
            qq          = qq(:);
            n_pairs     = numel(pp);

            %% evaluate pairwise displacement
            % unit vector of displacement
            delta_pq    = xp(:,pp) - xq(:,qq);
            r           = sqrt(sum(delta_pq.^2,1));
            rhat        = delta_pq ./ r;
            clear delta_pq;
            rirj        = reshape(rhat, [3 1 n_pairs]) .* reshape(rhat, [1 3 n_pairs]);
            rirj        = reshape(rirj, [3 3 P Q]);
            r0          = r == 0;
            rirj(:,:,r0)= repmat(eye(3)/3, [1 1 nnz(r0)]);

            %% evaluate correlation
            [mmat,nmat] = ndgrid(mrange, nrange);
            [RLL, RNN]  = obj.correlation(r, 0, mmat(:).', nmat(:).');
            RLL         = reshape(RLL, [1 1 P Q n_M n_N]);
            RNN         = reshape(RNN, [1 1 P Q n_M n_N]);
            R_impjnq    = rirj .* (RLL-RNN) + eye(3) .* RNN;
            % reorder to (3,M,P,3,M,Q) covariance between data tensors
            R_impjnq    = permute(R_impjnq, [1 5 3 2 6 4]);
        end

        %% reduce feature dimension
        function ret = reduceFeatures(obj, featureIndex)
            % reduceFeatures(featureIndex)
            % 
            % return a duplicate IsotropicTwoPointCorrelation object
            % with features in the feature tensor specified by featureIndex
            %
            % i.e. 3 x M feature tensor is feature_{ij}
            % is reduced to 3 x M' where
            %   j = featureIndex
            %   M'= length(featureIndex)
            arguments
                obj             (1,1)   IsotropicTwoPointCorrelation
                featureIndex    (1,:)   double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(featureIndex >= 1 & featureIndex <= obj.featureDimension), 'feature index outside of range [1,%d]', obj.featureDimension);
            Mprime          = length(featureIndex);
            ret             = IsotropicTwoPointCorrelation(obj.rvec, Mprime);
            reduced_pairs   = featureIndex(ret.pairs);
            [~,pair_map]    = ismember(reduced_pairs, obj.pairs, 'rows');
            % map data
            ret.CtC         = obj.CtC;
            ret.CtU         = obj.CtU(:, :, pair_map);
            ret.alpha       = obj.alpha(:, :, pair_map);
            assert(ret.n_covar == size(ret.alpha,3), 'wuh woh shaggy womefing went wong')
        end
    end
end