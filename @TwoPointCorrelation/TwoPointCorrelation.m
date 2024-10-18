classdef TwoPointCorrelation < handle
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % TwoPointCorrelation base class
    % 
    % defines the interface for constructing a two point correlation
    % function from scattered data, and for reconstructing a tensor field
    % from scattered data using Kriging interpolation
    
    properties
        spatialDimension    (1,1)   double  = 3;  % spatial dimension of the input data
        featureDimension    (1,1)   double  = 1;  % number of features
        basisDimension      (1,1)   double  = 1;  % spatial dimension of the spline basis functions
        splineorder         (1,1)   double  = 3;  % spline order, cubic spline = 3
        knots               (1,:)   cell    = {} % knots vector for spline basis
        n_knots             (1,:)   double  = 0; % number of knots
        n_basis             (1,:)   double  = 0; % number of spline basis functions
        n_covar             (1,1)   double = 1; % number of correlation functions == size(obj.pairs,1)
        pairs               (:,2)   double = [];% indices (m,n) for correlation function pairs
        pairmap             (:,:)   double = [];% mapping of indices (m,n) to obj.pairs
        noiseVariance       (1,1)   double = 0; % variance of measurement noise
    end

    methods
        %% constructor
        function obj = TwoPointCorrelation(D, M)
            % class constructor
            % create an empty TwoPointCorrelation with specified 
            if nargin < 1
                D   = 3;
                M   = 1;
            end

            % object initialisation
            obj.spatialDimension    = D;
            obj.featureDimension    = M;
            % empty knot vector
            obj.knots               = {[]};
            obj.n_knots             = 0;
            obj.n_basis             = 0;
            % by default, all pairs of features are evaluated
            % this may be overridden in superclass
            obj.pairmap             = reshape(1:M^2, M, M);
            [i,j,p]                 = find(obj.pairmap);
            obj.pairs               = [i(:) j(:)];
            obj.n_covar             = M^2;
        end

        %% find index of correlation function pair
        function ip = correlationIndex(obj, m, n)
            % correlationIndex(m,n)
            % 
            % get index of correlation function associated with feature
            % entries (m,n)
            arguments
                obj     (1,1)   TwoPointCorrelation
                m       (1,:)   double {mustBePositive,mustBeInteger}
                n       (1,:)   double {mustBePositive,mustBeInteger}
            end
            assert(all(m <= obj.featureDimension), 'm must be integer in range [1,%d]', obj.featureDimension);
            assert(all(n <= obj.featureDimension), 'n must be integer in range [1,%d]', obj.featureDimension);
            ip = obj.pairmap(sub2ind([obj.featureDimension obj.featureDimension], m, n));
        end

        %% splinebasis
        function [basis_ary, jmat, smat] = splinebasis(obj, x, m)
            % Bn_r = splinebasis(knots, r, m)
            % evaluate spline basis functions using spcol
            %
            % Input:
            %   x       (D,n_x)     break points
            %   m       (1,D)       derivative order (=0)
            %
            % where
            %   D   = obj.basisDimension    spatial dimension of spline interpolant
            %   n_x = size(x,2)             number of points to interpolate
            %
            % Output:
            % when D == 1, return
            %   Bm_ij       (n_x, n_knots-k) 
            %       m^th derivative of spline basis functions 
            %       j = 1 .. n_knots-k evaluated at each r(i), i = 1 .. n_r
            % 
            % when D > 1, return a cell array Bm_ij_ary, where 
            %   Bm_ij_ary{d}    (n_x, n_knots-k) 
            %       m(d)^th derivative of spline basis functions 
            %       j = 1 .. n_knots-k evaluated at each r(i), i = 1 .. n_r
            arguments
                obj     (1,1) TwoPointCorrelation
                x       (:,:) 
                m       (1,:) {mustBeNonnegative,mustBeInteger} = zeros(1,obj.basisDimension)
            end
            D           = size(x,1);
            n_x         = size(x,2);
            k           = obj.splineorder+1;
            assert(size(x,1) <= obj.basisDimension, 'size(x,1) must be <= %d', obj.basisDimension);
            assert(size(m,2) == D, 'derivative m must be (1,%d) vector', D);

            %% get spline interpolant in each spatial dimension
            basis_ary   = cell(1, D);
            for d = 1 : D
                try
                    % try using fastspcol if it is available
                    basis_ary{d} = fastspcol(knt2brk(obj.knots{d}), k, x(d,:), m(d))';
                catch
                    % fallback, use spcol
                    % sort values in unique, strict ascending order
                    [xd_sorted,~,ic] = unique(x(d,:), 'sorted');
                    if m(d) == 0
                        % evaluate basis function at x(d,:)
                        basis   = spcol(obj.knots{d}, k, xd_sorted, 'sparse', 'noderiv');
                    else
                        % evaluate m^th derivative of basis function
                        stride  = m(d)+1;
                        basis   = spcol(obj.knots{d}, k, brk2knt(xd_sorted,stride), 'sparse');% return sparse format
                        basis   = basis(stride:stride:end, :);
                    end
                    % map back to original input ordering
                    % the following does
                    %   Bm_ij       = Bm_ij(ic, :);
                    % but 5x faster!
                    n_unique_x  = length(xd_sorted);
                    P           = sparse(1:n_x, ic, ones(n_x,1), n_x, n_unique_x);
                    %basis   = basis(ic, :);
                    basis       = P * basis;
                    basis_ary{d}= basis;
                end
            end

            if nargout < 2
                % cell array output is not required for dimension 1
                if D == 1
                    basis_ary = basis_ary{1};
                end
                return; 
            end

            %% build spline interpolant
            % spline coefficients alpha are specified in a 
            %   (n_knots(1), n_knots(2), ...) array
            % which is flattened to a 
            %   (prod(n_knots),1) vector
            % the interpolation at x(:,p) can be achieved by the product
            %   smat(p,:) * alpha(jmat(p,:))
            n_max_coeffs= obj.splineorder + 1;
            smat        = ones([n_x n_max_coeffs*ones(1,D)]); 
            jmat        = ones([n_x n_max_coeffs*ones(1,D)]);
            for d = 1 : D
                % find inner product of spline basis coefficients
                %   B_i(x1) B_j(x2) B_k(x3) B_l(x4) ...
                % and their associated index into the coefficient matrix obj.alphaR
                %  i + j*n_basis(1) + k*n_basis(1)*n_basis(2) + l*n_basis(1)*n_basis(2)*n_basis(3) ...
                
                % obtain the non-zero spline coefficients in vals
                % and their associated column index in cols
                [vals,cols] = maxk(basis_ary{d}, n_max_coeffs, 2, 'ComparisonMethod', 'abs');
                sz      = [n_x ones(1,D)];
                sz(d+1) = n_max_coeffs;
                
                % evaluate inner product and index within obj.alphaR
                stride  = prod(obj.n_basis(1:d-1));
                vals    = full(vals); % [n_x, n_max_coeffs] array of spline coefficients 
                cols    = full(cols); % [n_x, n_max_coeffs] array of column indices
                smat    = smat .* reshape(vals, sz);
                jmat    = jmat +  reshape(cols-1, sz)*stride;
            end
            jmat        = reshape(jmat, [n_x n_max_coeffs^D]);
            smat        = reshape(smat, [n_x n_max_coeffs^D]);
        end

        %% splinebasis1
        function [basis_ary, jmat, smat] = splinebasis1(obj, x, m)
            % Bn_r = splinebasis(knots, r, m)
            % evaluate spline basis functions using spcol
            %
            % Input:
            %   x       (D,n_x)     break points
            %   m       (1,D)       derivative order (=0)
            %
            % where
            %   D   = obj.basisDimension    spatial dimension of spline interpolant
            %   n_x = size(x,2)             number of points to interpolate
            %
            % Output:
            % when D == 1, return
            %   Bm_ij       (n_x, n_knots-k) 
            %       m^th derivative of spline basis functions 
            %       j = 1 .. n_knots-k evaluated at each r(i), i = 1 .. n_r
            % 
            % when D > 1, return a cell array Bm_ij_ary, where 
            %   Bm_ij_ary{d}    (n_x, n_knots-k) 
            %       m(d)^th derivative of spline basis functions 
            %       j = 1 .. n_knots-k evaluated at each r(i), i = 1 .. n_r
            arguments
                obj     (1,1) TwoPointCorrelation
                x       (:,:) double
                m       (1,:) double {mustBeNonnegative,mustBeInteger} = zeros(1,obj.basisDimension)
            end
            D           = obj.basisDimension;
            n_x         = size(x,2);
            assert(obj.splineorder==1,'splinebasis1 is suitable only for first order spline object');
            assert(size(x,1) == D, 'spatial coordinate x must be of size (%d,n_x)', D);
            assert(size(m,2) == D, 'derivative m must be (1,%d) vector', D);

            %% get spline interpolant in each spatial dimension
            % ref: https://en.wikipedia.org/wiki/De_Boor%27s_algorithm
            %      https://en.wikipedia.org/wiki/B-spline
            basis_ary   = cell(1, D);
            jary        = cell(1, D);
            sary        = cell(1, D);
            for d = 1 : D
                xvec    = obj.knots{d}(1,2:end-1);
                assert(issorted(xvec, 'strictascend'), 'knots must be strictly ascending');
                assert(length(xvec) == obj.n_basis(d), 'expected n_basis == length(knots)')
                dx      = diff(xvec);
                % find index of nearest knot
                jnear   = knnsearch(xvec(:), x(d,:).', 'K', 1).';
                % find index j0 of first knot where x > knot(j0)
                j1      = jnear + (x(d,:) > xvec(1, jnear));
                j1      = min(j1, obj.n_basis(d));
                j0      = max(1, j1 - 1);
                % apply Cox-De-Boor recursion formula to get spline coef
                s0      = (x(d,:) - xvec(1, j0)) ./ dx(1,j0);
                s1      = 1 - s0;
                jary{d} = [j0;j1];
                sary{d} = [s0;s1];
                basis_ary{d} = sparse([1:n_x,1:n_x], [j0 j1], [s0 s1], n_x, obj.n_basis(d));
            end

            if nargout < 2
                % cell array output is not required for dimension 1
                if D == 1
                    basis_ary = basis_ary{1};
                end
                return; 
            end

            %% build spline interpolant
            % spline coefficients alpha are specified in a 
            %   (n_knots(1), n_knots(2), ...) array
            % which is flattened to a 
            %   (prod(n_knots),1) vector
            % the interpolation at x(:,p) can be achieved by the product
            %   smat(p,:) * alpha(jmat(p,:))
            smat        = ones([n_x 2*ones(1,D)]); 
            jmat        = ones([n_x 2*ones(1,D)]);
            for d = 1 : D
                % find inner product of spline basis coefficients
                %   B_i(x1) B_j(x2) B_k(x3) B_l(x4) ...
                % and their associated index into the coefficient matrix obj.alphaR
                %  i + j*n_basis(1) + k*n_basis(1)*n_basis(2) + l*n_basis(1)*n_basis(2)*n_basis(3) ...
                sz      = [n_x ones(1,D)];
                sz(d+1) = 2;
                stride  = prod(obj.n_basis(1:d-1));
                vals    = sary{d}; % [n_x, 2] array of spline coefficients 
                cols    = jary{d}; % [n_x, 2] array of column indices
                smat    = smat .* reshape(vals, sz);
                jmat    = jmat +  reshape(cols-1, sz)*stride;
            end
            jmat        = reshape(jmat, [n_x 2^D]);
            smat        = reshape(smat, [n_x 2^D]);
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

            arguments
                obj (1,1)   TwoPointCorrelation
                xp  (3,:)   double
                up  (3,:,:) double
                xq  (3,:)   double
                uq  (3,:,:) double
            end
            M = obj.featureDimension;
            P = size(xp, 2);
            Q = size(xq, 2);
            assert(size(up, 2) == M, 'feature array up must be of size [3,%d,%d]', M, P);
            assert(size(up, 3) == P, 'feature array up must be of size [3,%d,%d]', M, P);
            assert(size(uq, 2) == M, 'feature array uq must be of size [3,%d,%d]', M, Q);
            assert(size(uq, 3) == Q, 'feature array uq must be of size [3,%d,%d]', M, Q);
        end

        %% accumulate
        function accumulate(obj, correlation)
            % accumulate(correlation)
            % 
            % accumulate data from another two-point correlation model
            % is equivalent to performing addTrainingData with the data
            % used to train the correlation model <correlation>
            %
            % Input:
            %   correlation     (1,1)   TwoPointCorrelation
            arguments
                obj         (1,1) TwoPointCorrelation
                correlation (1,1) TwoPointCorrelation
            end
            error('not implemented in base class');
        end

        %% fit
        function fit(obj)
            % fit()
            %
            % fit underlying autocorrelation function to training data
            error('not implemented in base class');
        end

        %% Reynolds decomposition
        function [uprime, ubar, aprime, abar] = reynolds(obj, x, u, a)
            % reynolds(x, u, a)
            % evaluate the velocity fluctuation
            %   u'(x,t) = u(x,t) - E[u]
            % for feature index m
            % 
            % base class behaviour: assume mean flow is zero
            %
            % Input:
            %   x       (3,n_x) spatial coordinate of data
            %   u       (3,n_x) velocity
            %   a       (3,n_x) acceleration
            % Output:
            %   u'      (3,n_x) velocity fluctuation
            %   Ubar    (3,n_x) mean velocity at positoin x
            %   a'      (3,n_x) acceleration fluctuation
            %   Abar    (3,n_x) mean acceleration at position x
            arguments
                obj     (1,1)   TwoPointCorrelation
                x       (3,:)   double
                u       (3,:)   double
                a       (3,:)   double = zeros(3,0)
            end
            uprime = u;
            ubar   = zeros(size(u));
            aprime = a;
            abar   = zeros(size(a));
        end

        %% covariance
        function R =  covarianceTensor(obj, xp, xq)
            % covarianceTensor(xp, xq)
            % 
            % Evaluate the two-point covariance R_{imjn}(xp, xq) for
            % all pairs of data points xp and xq
            %
            % Input:
            %   xp      (3,P)   3D spatial coordinates of P points
            %   xq      (3,Q)   3D spatial coordinates of Q points
            % Output:
            %   R       (3,M,P,3,M,Q) covariance between data tensors
            arguments
                obj     (1,1) TwoPointCorrelation
                xp      (3,:) double
                xq      (3,:) double
            end
            P = size(xp, 2);
            Q = size(xq, 2);
            R = zeros(3, obj.featureDimension, P, 3, obj.featureDimension, Q);
            error('not implemented in base class');
        end

        %% covariance inner product
        function R_ip = covarianceInnerProduct(obj, xp, xq, uq, m)
            % covarianceInnerProduct(xp, xq, uq)
            %
            % Evaluate the inner product of the covariance tensor R(xp,xq) 
            % with the feature tensor uq
            % Input:
            %   xp      (3,P)   3D spatial coordinates of P points
            %   xq      (3,Q)   3D spatial coordinates of Q points
            %   uq      (3,M,Q) data tensor sampled at each of Q points
            %   m       (1,1)   index of feature tensor to evaluate
            % Output:
            %   RQ      (3,P) inner product between R_m(xp,xq) and uq
            arguments
                obj     (1,1) IsotropicTwoPointCorrelation
                xp      (3,:)   double
                xq      (3,:)   double
                uq      (3,:,:) double
                m       (1,1)   double {mustBePositive,mustBeInteger} = 1
            end
            M = obj.featureDimension;
            P = size(xp, 2);
            Q = size(xq, 2);
            assert(size(uq, 2) == M, 'feature dimension of uq (%d,%d,%d) must be equal to %d', size(uq), M);
            assert(size(uq, 3) == Q, 'number of data in (%d,%d,%d) feature uq must be equal to %d', size(uq), Q);

            %% iterate over particles p
            R_ip       = zeros([3 P]);
            for p = 1 : P
                R_pq         = obj.covarianceTensor(xp(:,p), xq, m, 1:M);
                R_ip(:,p)    = sum(R_pq .* shiftdim(uq, -3), [4 5 6]);
            end
        end

        %% kriging reconstruction
        function uq = interpolate(obj, xp, up, xq, m, n_modes_max)
            % interpolate data (xp,up) at query points xq using Kriging
            % regression, retaining up to n_modes degrees of freedom
            %
            % Input:
            %   xp          (3,P)   3D spatial coordinates of P sample points
            %   up          (3,M,P) data tensor sampled at each of Q points
            %   xq          (3,Q)   3D spatial coordinates of Q query points
            %   m           (1,1)   index of feature to reconstruct
            %   n_modes_max (1,1)   maximum number of modes used for fixed rank kriging reconstruction
            % Output:
            %   uq          (3,M,Q) Kriging interpolation of feature data at Q query points
            arguments
                obj     (1,1)   TwoPointCorrelation
                xp      (3,:)   double
                up      (3,:,:) double
                xq      (3,:)   double
                m       (1,1)   {mustBeInteger,mustBePositive}
                n_modes_max (1,1)   {mustBePositive} = 3000
            end
            M = obj.featureDimension;
            P = size(xp,2);
            Q = size(xq,2);
            assert(size(up, 2) == M, 'data points must be of size (3,%d,%d)', M, P);
            assert(size(up, 3) == P, 'data points must be of size (3,%d,%d)', M, P);
            %assert(m <= obj.featureDimension, 'index of feature tensor to reconstruct');

            %% evaluate two-point correlation of feature data
            EE          = obj.covarianceTensor(xp, xp);
            eventsize   = numel(up); % 3*M*P
            EE          = reshape(EE, [eventsize eventsize]);

            %% ensure symmetric correlation matrix
            EE          = 1/2 * (EE + EE.');

            %% report eigenvalue spectrum of correlation tensor
            fprintf('   solving for eigenvalues...\n');
            EE_eigs         = eig(EE);
            EE_eigs         = sort(EE_eigs,'descend');
            fprintf('      max eig: %f\n', max(EE_eigs));
            fprintf('      min eig: %f\n', min(EE_eigs));
            fprintf('      %d eigs < 0\n', nnz(EE_eigs<0));

            %% evaluate whitened event
            n_modes             = find(EE_eigs > 0, 1, 'last');
            n_modes             = min(n_modes, n_modes_max);
            EE_total_energy     = trace(EE);
            EE_truncated_energy = sum(EE_eigs(1:n_modes));
            fprintf('   reconstructing with %d/%d modes\n', n_modes, eventsize);
            fprintf('      total energy %g\n', EE_total_energy);
            fprintf('      truncated to %g\n', EE_truncated_energy);
            fprintf('      %0.2f%% of energy captured\n', EE_truncated_energy/EE_total_energy*100);
            fprintf('      solving for whitened event\n')
            %[Q, Sigma]      = svds(EE, n_modes, 'largest');
            [U,Sigma]       = svd(EE);
            % truncate
            U               = U(:, 1:n_modes);
            Sigma           = Sigma(1:n_modes, 1:n_modes);
            event           = up(:);
            event_proj      = U' * event(:);
            event_white     = U * (Sigma \ event_proj);

            %% reconstruct features at query points xq from whitened event
            uq              = obj.covarianceInnerProduct(xq, xp, reshape(event_white, [3 M P]), m);
            uq              = reshape(uq, [3 Q]);
        end
    end
end