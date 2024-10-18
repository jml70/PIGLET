classdef IsotropicCospectrum < IsotropicTwoPointCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicTwoPointCorrelation
    % extends IsotropicTwoPointCorrelation
    % 
    % a class to construct a two point correlation
    % function from scattered data, for a homogeneous and isotropic flow
    % using a spectral method

    properties
        kappa           (1,:)   double = [];% wavenumber cospectrum is sampled
        domainSize      (1,1)   double = 2*pi; % domain size
        n_k             (1,1)   double = 0; % number of wavenumber
        FtF             (:,:)   double = [];% longitudinal basis
        GtG             (:,:)   double = [];% transverse basis
        FtG             (:,:)   double = [];
        FtU             (:,:)   double = [];
        GtU             (:,:)   double = [];
        ftol            (1,1)   double = 1e-1;% definition of small kr for fbasis and gbasis
    end

    methods
        %% constructor
        function obj = IsotropicCospectrum(kappa, featureDimension)
            % IsotropicCospectrum(kvec, featureDimension, refinement)
            %
            % create an empty IsotropicCospectrum structure with the
            % following parameters
            %
            % Input:
            %   kappa               (1,:)   double
            %       wavenumbers (>0) to evaluate cospectrum
            %       cospectrum is averaged over different orientations k^ of
            %       the wavenumber vector k = k^ * kappa(j)
            %   featureDimension    (1,1)   double
            %       size M of 3xM feature tensor
            % default arguments
            arguments
                kappa               (1,:)   double {mustBeNonnegative}
                featureDimension    (1,1)   double {mustBePositive,mustBeInteger} = 1
            end
            
            % base class constructor
            obj         = obj@IsotropicTwoPointCorrelation([0 pi], featureDimension);
            % specify wavenumber coordinate
            assert(kappa(1) == 0, 'first element of kappa must be zero');
            obj.kappa   = kappa;
            obj.n_k     = length(kappa);
            % initialise cospectrum
            obj.alpha   = zeros(obj.n_k, 2, obj.n_covar);
            obj.FtF     = zeros(obj.n_k, obj.n_k);
            obj.GtG     = zeros(obj.n_k, obj.n_k);
            obj.FtG     = zeros(obj.n_k, obj.n_k);
            obj.FtU     = zeros(obj.n_k, obj.n_covar);
            obj.GtU     = zeros(obj.n_k, obj.n_covar);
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
            M           = obj.featureDimension;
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

            %% evaluate basis function
            [F,G]       = obj.fgbasis(r);
            obj.FtF     = obj.FtF + F*F.';
            obj.GtG     = obj.GtG + G*G.';
            obj.FtG     = obj.FtG + F*G.';

            %% accumulate cospectrum
            for ip = 1 : obj.n_covar
                m       = obj.pairs(ip, 1);
                n       = obj.pairs(ip, 2);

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
                
                %% add to sum
                obj.FtU(:,ip) = obj.FtU(:,ip) + F * R_LL(:);
                obj.GtU(:,ip) = obj.GtU(:,ip) + G * R_NN(:);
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
                obj         (1,1) IsotropicCospectrum
                correlation (1,1) IsotropicCospectrum
            end
            correlation.GtG = correlation.GtG + obj.GtG;
            correlation.FtF = correlation.FtF + obj.FtF;
            correlation.GtU = correlation.GtU + obj.GtU;
            correlation.FtU = correlation.FtU + obj.FtU;
        end
        
        %% fit correlation function to training data
        function fit(obj, solenoidal)
            % fit(solenoidal)
            %
            % fit correlation function to training data
            %
            % Input:
            %   solenoidal  (1,1)   logical
            %       flag indicating whether solenoidal relationships
            %       between longitudinal/transverse correlations should be
            %       enforced
            arguments
                obj         (1,1)   IsotropicCospectrum
                solenoidal  (1,1)   logical = true
            end

            
            opts        = optimoptions('lsqlin', 'algorith','active-set', 'Display', 'off');
            % solve for autocorrelation pairs first
            % then solve for cross-correlation, since this uses
            % autocorrelation data
            [~,ip_order]= sort(obj.pairs(:,1) == obj.pairs(:,2),'descend');

            for ip = ip_order.'
                %% set up linear system
                m           = obj.pairs(ip, 1);
                n           = obj.pairs(ip, 2);
                Sigma       = [obj.FtF; obj.GtG];
                y           = [obj.FtU(:,ip); obj.GtU(:,ip)];
                
                % set positive definite condition for autocorrelations
                A           = [];
                b           = [];
                if m == n
                    % spectrum must be monotonic decreasing and positive
                    % A*alpha evaluates difference alpha(n+1)-alpha(n)
                    % monotonic decreasing
                    %   alpha(n+1) < alpha(n)
                    % implies
                    %   alpha(n+1) - alpha(n) <= 0
                    A           = sparse([1:obj.n_k-1, 1:obj.n_k-1], ...
                                         [1:obj.n_k-1, 2:obj.n_k], ...
                                         [-ones(1,obj.n_k-1), ones(1,obj.n_k-1)], obj.n_k-1, obj.n_k);
                    b           = zeros(obj.n_k-1,1);
                    % positivity constraint
                    alpha_LB    = zeros(obj.n_k,1);
                    % no upper bound
                    alpha_UB    = inf(obj.n_k,1);
                else
                    % m != n
                    % cospectrum must satisfy bounds of a correlation
                    % coefficient
                    %   |E_{mn}(k)| <= sqrt(E_{nn}(k) E_{mm}(k))
                    ip_mm       = obj.pairmap(m, m);
                    ip_nn       = obj.pairmap(n, n);
                    alpha_UB    = +sqrt(max(0,obj.alpha(:,1,ip_mm) .* obj.alpha(:,1,ip_nn)));
                    alpha_LB    = -alpha_UB;
                end

                %% solve linear system
                alpha0      = Sigma \ y;
                alpha_LL    = lsqlin(Sigma, y, A, b, [], [], alpha_LB, alpha_UB, alpha0, opts);
                obj.alpha(:,1,ip) = alpha_LL;
                obj.alpha(:,2,ip) = alpha_LL;
            end
        end

        %% correlation
        function [RLL, RNN] = correlation(obj, ri, derivative, m, n)
            % [RLL, RNN] = correlation(r, derivative)
            %
            % Evaluate the longitudinal and transverse correlation 
            % functions at scalar separation r
            %
            % Optionally, if derivative is specified, evaluate instead the
            % derivative d^m/dr^m RLL(r) and d^m/dr^m RLL(r)
            % at order m = derivative
            % 
            % Input:
            %   r           (1,n_r)   scalar distance between points
            %   derivative  (1,1)     order of derivative to take (=0)
            % Output:
            %   RLL         (n_r,obj.n_covar) longitudinal correlation function
            %   RNN         (n_r,obj.n_covar) transverse   correlation function
            arguments
                obj         (1,1)   IsotropicCospectrum
                ri          (1,:)   double {mustBeNonnegative} = []
                derivative  (1,1)   double {mustBeNonnegative,mustBeInteger} = 0
                m           (1,:)   double {mustBePositive,mustBeInteger} = [];
                n           (1,:)   double {mustBePositive,mustBeInteger} = [];
            end
            
            %% size of input
            n_ri    = numel(ri);
            ri      = ri(:).';
            
            if isempty(m) || isempty(n)
                ipairs  = 1 : obj.n_covar;
            else
                ipairs  = obj.correlationIndex(m, n);
            end
            npairs  = length(ipairs);
            
            %% evaluate basis functions
            RLL     = zeros(n_ri,npairs);
            RNN     = zeros(n_ri,npairs);
            [F_i,G_i]=obj.fgbasis(ri, derivative);
            for n = 1 : npairs
                ip = ipairs(n);
                RLL(:,n) = F_i.' * obj.alpha(:,1,ip);
                RNN(:,n) = G_i.' * obj.alpha(:,2,ip);
            end
        end

        %% reduce feature dimension
        function ret = reduceFeatures(obj, featureIndex)
            % reduceFeatures(featureIndex)
            % 
            % return a duplicate IsotropicCospectrum object
            % with features in the feature tensor specified by featureIndex
            %
            % i.e. 3 x M feature tensor is feature_{ij}
            % is reduced to 3 x M' where
            %   j = featureIndex
            %   M'= length(featureIndex)
            arguments
                obj             (1,1)   IsotropicCospectrum
                featureIndex    (1,:)   double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(featureIndex >= 1 & featureIndex <= obj.featureDimension), 'feature index outside of range [1,%d]', obj.featureDimension);
            Mprime          = length(featureIndex);
            ret             = IsotropicCospectrum(obj.kappa, Mprime);
            reduced_pairs   = featureIndex(ret.pairs);
            [~,pair_map]    = ismember(reduced_pairs, obj.pairs, 'rows');
            % map data
            ret.FtF         = obj.FtF;
            ret.GtG         = obj.GtG;
            ret.FtG         = obj.FtG;
            ret.FtU         = obj.FtU(:, pair_map);
            ret.GtU         = obj.GtU(:, pair_map);
            ret.alpha       = obj.alpha(:, :, pair_map);
            assert(ret.n_covar == size(ret.alpha,3), 'wuh woh shaggy womefing went wong')
        end
        
        %% basis functions for longitudinal and transverse correlation
        function [f, g] = fgbasis(obj, r, m)
            % [F_i(r), G_i(r)] = gbasis(r)
            %
            % evaluate basis functions F_i(r), G_i(r) at radial coordinate r
            %
            % Input:
            %   r       (1,:)   radial coordinate r
            %   m       (1,1)   index of m^th derivative to evaluate
            %       d^m F_i(r) / d_r^m
            %       d^m G_i(r) / d_r^m
            % Output:
            %   g       (n_kappa,n_r) double array of basis functions
            arguments
                obj     (1,1)   IsotropicCospectrum
                r       (1,:)   double
                m       (1,1)   double {mustBeNonnegative,mustBeInteger} = 0
            end
            kr      = obj.kappa(:).*r;
            switch(m)
            case 0
                f       = cos(kr);
                g       = f - 0.5*kr.*sin(kr);
            case 1
                f       = -obj.kappa(:).*sin(kr);
                g       = -0.5*obj.kappa(:).*(3*sin(kr) + kr.*cos(kr));
            otherwise
                error('derivative %d not implemented', m);
            end
        end
    end
end