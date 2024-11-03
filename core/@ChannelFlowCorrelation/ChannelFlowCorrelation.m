classdef ChannelFlowCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % ChannelFlowCorrelation
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for turbulent channel flow
    %
    properties
        x1prime     (1,:)   double = [];% second coordinate for wall normal direction
        x1vec       (1,:)   double = [];% coordinate for wall normal direction
        x2vec       (1,:)   double = [];% streamwise coordinate
        x3vec       (1,:)   double = [];% spanwise coordinate
        xwall       (1,:)   double = [];% wall position
        n_x         (1,4)   double = 0; % number of break points in (x1',x1,x2,x3) directions   
        n_wall      (1,1)   double = 0; % number of wall boundary conditions
        domain      (1,3)   double = [1 2*pi 2*pi];% size of domain covered by grid
        % mean velocity profile U(x1')
        alphaU      (:,3)   double = 0;% spline coefficients for mean velocity profile
        alphaUU     (:,3,3) double = 0;% spline coefficients for velocity variance
        CtY_U       (:,3)   double = 0;% RHS of least squares fit for mean flow
        CtY_UU      (:,3,3) double = 0;% RHS of least squares fit for Reynolds stress
        CtC_U       (:,:)   double = 0;% LHS of least squares fit for mean flow
        CtC_UU      (:,:)   double = 0;% LHS of least squares fit for Reynolds stress
        % two point correlation Rij(x1',x1,x2,x3)
        alphaR          (:,9,:) double  = [];    % spline coefficients for two point correlation function
        % fourier transform of two point correlation Rij^(x1', x1, k2, k3)
        k2vec       (1,:)     double    = [];   % wavenumber axis in x2 direction
        k3vec       (1,:)     double    = [];   % wavenumber axis in x3 direction
        kPSD        (:,2)     double    = [];   % array of wavenumber pairs
        nPSD        (1,1)     double = 0;       % number of wavenumber pairs
        CtC_cospectrum  (1,:)   cell    = {0};  % LHS of least squares fit for correlation for each lag
        CtY_cospectrum  (1,:)   cell    = {0};  % RHS of least squares fit for correlation for each lag
        CtY_RDF         (1,:)   cell    = {0};  % RDF in x1',x1,x2,x3 coordinates for each lag
        CtY_rdf_xx      (1,:)   cell    = {0};  % RDF in x1',x1 plane for each lag
        RDF_yz          (1,:)   cell    = {0};  % RDF in x2-x3 plane for each lag
        nPairsAdded     (1,:)   double  = 0;    % number of particle pairs added for each lag
        % legacy
        CtY_PSD     (1,:)     cell   = {0}
        CtC_PSD     (:,:)     double = [0]
    end

    methods
        %% constructor
        function obj = ChannelFlowCorrelation(x1, x2, x3, xwall, tau)
            % default arguments
            arguments
                x1          (1,:)   double
                x2          (1,:)   double
                x3          (1,:)   double
                xwall       (1,:)   double = []
                tau         (1,:)   double = 0
            end

            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);
            % initialise coordinate vectors
            obj.x1prime = x1;
            obj.x1vec   = x1;
            obj.x2vec   = x2;
            obj.x3vec   = x3;
            obj.n_x     = [length(x1) length(x1) length(x2) length(x3)];
            obj.xwall   = sort(xwall, 'ascend');
            obj.n_wall  = length(xwall);
            %assert(obj.n_wall == 2, 'expected lengt(xwall)==2');
            %assert(all(xwall(1) < x1p & xwall(2) > x1p), 'x1'' must be within [%f,%f]', xwall);
            %assert(all(xwall(1) < x1  & xwall(2) > x1 ), 'x1 must be within [%f,%f]', xwall);

            %% define wavenumber axes for fitting data spectrally
            nx2         = length(x2);
            nx3         = length(x3);
            L2          = mean(diff(x2)) * length(x2);
            L3          = mean(diff(x3)) * length(x3);
            %[~,obj.k2vec,obj.k3vec]=nufft2grid(0, [0 0], [length(x2) length(x3)], [L2 L3]);
            obj.k2vec   = [0:floor(nx2/2), -ceil(nx2/2)+1:-1] * 2*pi/L2;
            obj.k3vec   = [0:floor(nx3/2), -ceil(nx3/2)+1:-1] * 2*pi/L3;
            [k2m,k3m]   = ndgrid(obj.k2vec, obj.k3vec);
            obj.kPSD    = [k2m(:) k3m(:)];
            obj.nPSD    = numel(k2m);

            %% define knot vector for spline basis
            k           = obj.splineorder+1;
            obj.knots   = {augknt(sort([xwall, x1]),k), augknt(sort([xwall, x1]),k), augknt(x2,k), augknt(x3,k)};
            % number of spline basis functions
            obj.n_knots = cellfun(@(x) length(x), obj.knots);
            obj.n_basis = obj.n_knots - k; 
            obj.basisDimension=4;
            % number of spline coefficients
            n_alpha     = prod(obj.n_basis);
            % size of domain
            obj.domain  = [max(obj.knots{1})-min(obj.knots{1}), L2, L3];
            
            %% allocate memory for fitting of mean flow
            % the coefficients alphaU(:,i) correspond to mean flow profile
            % for U_i(x1') (nominally, U_1(x1') = U_3(x1') = 0)
            obj.alphaU    = zeros(obj.n_basis(1), 3);
            obj.CtC_U     = zeros(obj.n_basis(1), obj.n_basis(1));
            obj.CtY_U     = zeros(obj.n_basis(1), 3);
            obj.CtY_UU    = zeros(obj.n_basis(1), 3, 3);

            %% allocate memory for spectral spline fitting
            obj.CtC_PSD   = spalloc(obj.n_basis(1)^2, obj.n_basis(1)^2, obj.n_basis(1)*(1+obj.splineorder)^2);
            obj.CtY_PSD   = repmat({0}, [1 obj.n_covar]);
            obj.CtY_RDF   = repmat({0}, [1 obj.n_covar]);
            obj.RDF_yz    = {0};
            obj.CtY_rdf_xx= {0};

            %% allocate memory for spline coefficient fitting
            % the coefficients alpha(:,k,:) correspond to the correlation
            % tensor entries
            %   R_ij(x1, 0, 0, x1', x2', x3')
            %   k = 1   u1 u1'
            %       2   u2 u1'
            %       3   u3 u1'
            %       4   u1 u2'
            %       5   u2 u2'
            %       6   u3 u2'
            %       7   u1 u3'
            %       8   u2 u3'
            %       9   u3 u3'
            obj.alphaR    = zeros(n_alpha, 9, obj.n_covar);
            obj.CtC_cospectrum     = repmat({0}, [1 obj.n_covar]);
            obj.CtY_cospectrum     = repmat({0}, [1 obj.n_covar]);
        end

        %% Reynolds decomposition
        function [uprime, ubar, aprime, abar] = reynolds(obj, x, u, a)
            % reynolds(x, u, m)
            % evaluate the velocity fluctuation and mean flow
            %   u'(x,t) = u(x,t) - E[u]
            %   Ubar(x) = E[u]
            % for feature index m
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
                obj     (1,1)   ChannelFlowCorrelation
                x       (3,:)   double
                u       (3,:)   double
                a       (3,:)   double = zeros(3,0)
            end
            n_points    = size(x,2);
            assert(size(u,2) == n_points, 'x and u must be the same size');
            
            %% find mean velocity U1(x1')
            basis       = obj.splinebasis(x(1,:), 0);
            U_x         = basis * obj.alphaU;
            % U_x is of size (n_points,3)

            %% reynolds decomposition of velocity
            ubar        = U_x.'; % 3 x n_points
            uprime      = u-ubar;

            %% reynolds decomposition of acceleration
            % assume zero mean flow for now
            abar        = zeros(size(a));
            aprime      = a;
        end

        %% Reynolds stress
        function [uiuj, aiaj] = reynoldsStress(obj, x)
            arguments
                obj         (1,1)   ChannelFlowCorrelation
                x           (3,:)   double
            end
            %% find Reynolds stress tensor uiuj(x1')
            basis       = obj.splinebasis(x(1,:), 0);
            uiuj        = tensorprod(full(basis), obj.alphaUU, 2, 1);
            % uiuj is of size (n_points,3,3)
            
            %% find acceleration tensor aiaj(x')
            % zeros for now
            if nargout>1
                aiaj    = zeros(size(uiuj));
            end
        end

        %% reset training data for mean flow
        function resetMeanTrainingData(obj)
            % resetMeanTrainingData()
            %
            % reset history of training data used to find mean flow
            obj.CtC_U = 0;
            obj.CtY_U = 0;
        end

        %% reset training data for variance
        function resetVarianceTrainingData(obj)
            % resetVarianceTrainingData()
            %
            % reset the history of training data used to find single point
            % variance and covariance
            obj.CtY_UU = 0;
            obj.CtC_U  = 0;
        end

        %% reset training data for two-point correlation
        function resetTrainingData(obj)

        end

        %% add training data for mean flow
        function addMeanTrainingData(obj, xp_t, up_t)
            % addMeanTrainingData(xp, up, xq, uq)
            % adds training data to build mean flow using basis splines
            %
            % correlation is built from points 
            %   xp_t{m}(:,p)
            % and their associated velocity
            %   up_t{m}(:,p)
            % at times 
            %   m = obj.tau(i) and n = obj.tau(j)
            % where
            %   p = 1..P(m)
            % Input:
            %   xp_t    (1,:)   cell
            %       3D spatial coordinates of P scattered data points
            %       contains (3,P(m)) double arrays of coordinates
            %   up_t    (1,:)   cell
            %       3D velocity data sampled at each point p and lag m
            %           (obj.lags(m), xp_t{m}(:,p))
            arguments
                obj     (1,1)   ChannelFlowCorrelation
                xp_t    (1,:)   cell
                up_t    (1,:)   cell
            end
            M       = obj.featureDimension;
            
            % xp_t must be right size
            assert(size(xp_t,2) == obj.featureDimension, 'xp_t must be a cell vector [1,%d]', M);
            assert(size(up_t,2) == obj.featureDimension, 'up_t must be a cell vector [1,%d]', M);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), xp_t);
            u_P     = cellfun(@(x) size(x,2), up_t);
            for m = 1 : M
                assert(u_P(m) == P(m), 'size(up_t{%d}) must match size(xp_t{%d})', m, m);
            end

            %% add training data for mean flow
            for m = 1 : M
                % get spline interpolation operator along x1' direction only
                Ui              = up_t{m}.'; % P(m) x 3 array of velocity
                UiUj            = reshape(Ui, [P(m) 1 3]) .* Ui; % P(m) x 3 x 3 array
                % spline basis functions B0 as P(m) x n_basis(1) array
                B0              = obj.splinebasis(xp_t{m}(1,:), 0);
                obj.CtC_U       = obj.CtC_U      + B0.' * B0;
                % only streamwise component is nonzero
                obj.CtY_U(:,2)  = obj.CtY_U(:,2) + B0.' * Ui(:,2);
            end
        end

        %% add training data
        function addTrainingData(obj, xp_t, up_t, excludeself)
            % addTrainingData(xp, up, xq, uq)
            % adds training data to build a two point correlation function
            % 
            % correlation is built from all possible pairs of points 
            %   xp_t{m}(:,p)   and xp_t{n}(:,q) 
            % and their associated features
            %   up_t{m}(:,p)   and up_t{n}(:,q)
            % at times 
            %   m = obj.tau(i) and n = obj.tau(j)
            % where
            %   p = 1..P(m)    and q=1..P(n)
            % 
            % Input:
            %   xp_t    (1,:)   cell
            %       3D spatial coordinates of P scattered data points
            %       contains (3,P(m)) double arrays of coordinates
            %   up_t    (1,:)   cell
            %       3D velocity data sampled at each point p and lag m
            %           (obj.lags(m), xp_t{m}(:,p))
            arguments
                obj     (1,1)   ChannelFlowCorrelation
                xp_t    (1,:)   cell
                up_t    (1,:)   cell
                excludeself (1,1) logical = true
            end
            M       = obj.featureDimension;
            assert(M == 1, 'ChannelFlowCorrelation.addTrainingData only implemented for M=1');
            
            % xp_t must be right size
            assert(size(xp_t,2) == obj.featureDimension, 'xp_t must be a cell vector [1,%d]', M);
            assert(size(up_t,2) == obj.featureDimension, 'up_t must be a cell vector [1,%d]', M);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), xp_t);
            u_P     = cellfun(@(x) size(x,2), up_t);
            for m = 1 : M
                assert(u_P(m) == P(m), 'size(up_t{%d}) must match size(xp_t{%d})', m, m);
            end
            usegpu          = gpuDeviceCount() > 0;
            %% evaluate velocity fluctuation
            for m = 1 : M
                up_t{m}     = obj.reynolds(xp_t{m}, up_t{m}, m);
            end

            %% sort input along x1 direction for speed
            pos             = xp_t{1}';
            vel             = up_t{1}';
            [~,ord]         = sort(pos(:,1));
            pos             = pos(ord,:);
            vel             = vel(ord,:);

            %% evaluate spline basis functions
            % basis function at each of m knots
            B0_m             = obj.splinebasis(pos(:,1)', 0);
            % B0_m is P x n_basis(1)

            %% add training data for variance
            UiUj            = reshape(vel, [P 1 3]) .* vel; % P x 3 x 3 array
            obj.CtC_UU      = obj.CtC_UU    + B0_m.' * B0_m;
            obj.CtY_UU      = obj.CtY_UU    + reshape(B0_m.' * UiUj(:,:), [obj.n_basis(1) 3 3]);

            %% evaluate RDF in x2,x3 direction
            n_x2            = obj.n_x(3);
            n_x3            = obj.n_x(4);
            n_basis         = obj.n_basis(1);
            % evaluate fourier transform over x2,x3 direction
            weights         = ones(P,1);
            [w_hat,k2,k3]   = nufft2grid(weights, pos(:,[2 3]), obj.n_x([3 4]), obj.domain([2 3]));
            assert(isequal(k2, obj.k2vec), 'expected wavenumber vector in x2 dimension to match');
            assert(isequal(k3, obj.k3vec), 'expected wavenumber vector in x3 dimension to match');
            RDF             = w_hat .* conj(w_hat);
            RDF             = RDF - P*excludeself;  % exclude self contribution
            nPairsAdded     = P*(P-1*excludeself);  % number of pairs excluding self
            obj.RDF_yz{1}   = obj.RDF_yz{1}   + RDF;
            obj.nPairsAdded = obj.nPairsAdded + nPairsAdded;

            %% evaluate nonuniform fourier transform
            % weight velocity by basis function
            B0_u1           = full(weights .* vel(:,1) .* B0_m); % u1 velocity weighted basis function
            B0_u2           = full(weights .* vel(:,2) .* B0_m); % u2 velocity weighted basis function
            B0_u3           = full(weights .* vel(:,3) .* B0_m); % u3 velocity weighted basis function
            B0_w            = full(weights .* B0_m);             % weighted basis function
            B0_hat          = zeros(n_x2, n_x3, obj.n_basis(1));
            ui_hat          = zeros(n_x2, n_x3, obj.n_basis(1), 3);
            for m = 1 : obj.n_basis(1)
                B0_hat(:,:,m)    = nufft2grid(B0_w(:,m),  pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
                ui_hat(:,:,m,1)  = nufft2grid(B0_u1(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
                ui_hat(:,:,m,2)  = nufft2grid(B0_u2(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
                ui_hat(:,:,m,3)  = nufft2grid(B0_u3(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
            end
            B0_hat          = permute(B0_hat, [3 1 2]);     % n_basis(1) x n_x2 x n_x3
            ui_hat          = permute(ui_hat, [3 1 2 4]);   % n_basis(1) x n_x2 x n_x3 x 3

            %% evaluate cospectrum contribution for all particle pairs
            % normal matrix contribution for particle pairs
            obj.CtC_cospectrum{1}    = obj.CtC_cospectrum{1} + B0_m.' * B0_m * (P-1*excludeself);
            
            % obervation matrix contribution for particle pairs
            rdf_xx_sum      = zeros(n_basis, n_basis);
            RDF_xxyz_sum    = repmat({0}, [n_basis 1]);
            cospectrum_sum  = repmat({0}, [n_basis 1]);
            [k2mat,k3mat]   = ndgrid(k2,k3);
            k2mat           = shiftdim(k2mat, -1); % 1 x n_x2 x n_x3
            k3mat           = shiftdim(k3mat, -1); % 1 x n_x2 x n_x3
            B0_full         = full(B0_m);
            B0_sum          = full(sum(B0_m, 1).');% n_basis x 1

            % convert inputs to gpuArray
            if usegpu
                k2mat           = gpuArray(k2mat);
                k3mat           = gpuArray(k3mat);
                B0_sum          = gpuArray(B0_sum);
                B0_full         = gpuArray(B0_full);
                B0_hat          = gpuArray(B0_hat);
                ui_hat          = gpuArray(ui_hat);
                pos             = gpuArray(pos);
                vel             = gpuArray(vel);
            end

            parfor m = 1 : obj.n_basis(1)
                %% find all particles p corresponding to this basis function
                pp              = find(B0_m(:,m)).';
                tic;
                
                %% accumulate over particles involved in sum
                cospectrum      = 0;
                RDF_xxyz        = 0;
                rdf_xx          = 0;
                if usegpu
                    cospectrum  = gpuArray(cospectrum);
                    RDF_xxyz    = gpuArray(RDF_xxyz);
                    rdf_xx      = gpuArray(rdf_xx);
                end

                for p = pp
                    %% contribution to two-point particle density
                    phase           = exp(-1i*(k2mat*pos(p,2) + k3mat*pos(p,3)));%        1 x n_x2 x n_x3
                    wp_dot_B0       = B0_full(p,m) .* phase;                    %         1 x n_x2 x n_x3
                    wq_dot_B0       = B0_hat;                                   %   n_basis x n_x2 x n_x3
                    % compute RDF in physical and fourier space, excluding self-interaction term
                    RDF_self        = B0_full(p,m) * B0_full(p,:).';            %   n_basis x 1    x 1      
                    % accumulate, excluding self-interaction term
                    RDF_xxyz        = RDF_xxyz + conj(wp_dot_B0) .* wq_dot_B0 - RDF_self*excludeself;
                    rdf_xx          = rdf_xx   + B0_full(p,m) * B0_sum - RDF_self*excludeself;

                    %% two-point velocity cospectrum function
                    %up_dot_B0       = B0_full(p,m) .* phase .* reshape(vel(p,:), [1 1 1 3 1]); 
                    up_dot_B0       = B0_full(p,m) .* phase .* reshape(vel(p,:), [1 1 1 3 1]); 
                    % up_dot_B0 is          1       x n_x2 x n_x3 x 3 x 1
                    uq_dot_B0       = reshape(ui_hat, [n_basis n_x2 n_x3 1 3]);
                    % uq_dot_B0 is          n_basis x n_x2 x n_x3 x 1 x 3   
                    % cospectrum_self is    n_basis x    1 x    1 x 3 x 3
                    cospectrum_self = B0_full(p,m) .* B0_full(p,:).' .* shiftdim(vel(p,:)' * vel(p,:), -3);
                    cospectrum      = cospectrum + conj(up_dot_B0) .* uq_dot_B0 - cospectrum_self*excludeself;
                    %cospectrum      = cospectrum + up_dot_B0 .* conj(uq_dot_B0) - cospectrum_self*excludeself;
                end 

                %% accumulate shared memory outside loop for speed
                cospectrum_sum{m}   = cospectrum_sum{m} + gather(cospectrum);
                RDF_xxyz_sum{m}     = RDF_xxyz_sum{m}   + gather(RDF_xxyz);
                rdf_xx_sum(:,m)     = rdf_xx_sum(:,m)   + gather(rdf_xx);
                fprintf('m=%d, %.2f s\n',m,toc);
            end
            % order as n_basis x 3 x n_basis x 3 x n_x2 x n_x3
            cospectrum_sum          = cell2mat(shiftdim(cospectrum_sum, -5));
            cospectrum_sum          = permute(cospectrum_sum, [6 4 1 5 2 3]);
            %cospectrum_sum          = permute(cospectrum_sum, [1 4 6 5 2 3]);
            % order as n_basis x n_basis x n_x2 x n_x3
            RDF_xxyz_sum            = cell2mat(shiftdim(RDF_xxyz_sum, -3));
            RDF_xxyz_sum            = permute(RDF_xxyz_sum, [1 4 2 3]);
            % accumulate
            obj.CtY_rdf_xx{1}       = obj.CtY_rdf_xx{1}     + rdf_xx_sum;
            obj.CtY_RDF{1}          = obj.CtY_RDF{1}        + RDF_xxyz_sum;
            obj.CtY_cospectrum{1}   = obj.CtY_cospectrum{1} + cospectrum_sum;  
            %return;
            
            %% check conjugate symmetry
            norm(obj.CtY_rdf_xx{1}-obj.CtY_rdf_xx{1}','fro')
            symerr=obj.CtY_cospectrum{1} - permute(conj(obj.CtY_cospectrum{1}), [3 4 1 2 5 6]);
            norm(symerr(:))
            symerr=obj.CtY_RDF{1} - permute(conj(obj.CtY_RDF{1}), [2 1 3 4]);
            norm(symerr(:))
        end

        %% fit mean flow to training data
        function [U_mean] = fitMeanFlow(obj, lambdaU)
            % fitMeanFlow(lambda)
            %
            % fit correlation function to training data for mean flow
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            arguments
                obj         (1,1)   ChannelFlowCorrelation
                lambdaU     (1,1)   double {mustBeNonnegative} = 0
            end

            %% construct derivative penalty on knots
            % note: this weights all knots equally, so curvature penalty is strongest
            % near wall
            fprintf('fitting mean flow:\n');
            % define second order gradient penalty
            D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
            DtD             = D2_x1.' * D2_x1;
            % evaluate spline fit
            Sigma           = obj.CtC_U + lambdaU * DtD;
            fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
            fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_U)));
            
            %% define wall boundary condition
            % add symmetry condition for wall
            % B(x)*alpha = 0 at x=x_wall
            B0_wall         = obj.splinebasis(obj.xwall, 0); % basis function
            U_wall          = zeros(length(obj.xwall), 1);

            %% solve regularised system with linear equality constraints
            % constrained solution using lsqlineq
            obj.alphaU      = zeros(obj.n_basis(1), 3);
            obj.alphaU(:,2) = lsqlineq(Sigma, obj.CtY_U(:,2), B0_wall, U_wall);
            
            %% evaluate on x1 grid
            B0_x1           = obj.splinebasis(obj.x1vec, 0);
            U_mean          = B0_x1 * obj.alphaU;
        end

        %% fit reynolds stresses to training data
        function uiuj_mean = fitReynoldsStress(obj, lambdaU, applyBC)
            % fitMeanFlow(lambda)
            %
            % fit correlation function to training data for mean flow
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            arguments
                obj         (1,1)   ChannelFlowCorrelation
                lambdaU     (1,1)   double {mustBeNonnegative} = 0
                applyBC     (1,1)   logical = true
            end

            %% construct derivative penalty on knots
            % note: this weights all knots equally, so curvature penalty is strongest
            % near wall
            fprintf('fitting reynolds stress:\n');
            % define second order gradient penalty
            D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
            DtD             = D2_x1.' * D2_x1;
            % evaluate spline fit
            Sigma           = obj.CtC_UU + lambdaU * DtD;
            fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
            fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_UU)));
            
            %% define wall boundary condition
            % add symmetry condition for wall
            % B(x)*alpha = 0 at x=x_wall
            B0_wall         = obj.splinebasis(obj.xwall, 0); % basis function
            B1_wall         = obj.splinebasis(obj.xwall, 1); % first derivative
            uu_wall         = zeros(length(obj.xwall), 1);

            %% solve regularised system with linear equality constraints
            if applyBC
                % constrained solution using lsqlineq
                obj.alphaUU = lsqlineq(Sigma, obj.CtY_UU, [B0_wall; B1_wall], [uu_wall; uu_wall]);
            else
                obj.alphaUU = pagemldivide(Sigma, obj.CtY_UU);
            end
            
            %% evaluate on x1 grid
            B0_x1           = full(obj.splinebasis(obj.x1vec, 0));
            uiuj_mean       = pagemtimes(full(B0_x1), obj.alphaUU);
        end

        %% fit correlation function
        function [Rij_grid, rdf_grid, rdf_yz, rdf_xx] = fit(obj, solenoidal, noslip, posdef, pgtol)
            % fit(solenoidal)
            %
            % fit two-point correlation function to training data
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            %   solenoidal  (1,1)   solenoidal flag. if true, enforces mass
            %                       continuity of incompressible velocity field
            %   noslip      (1,1)   wall boundary condition flag. if true, enforces
            %                       no slip condition at walls
            %   posdef      (1,1)   positive definite flag. if true,
            %                       enforces correlation to be positive definite
            arguments
                obj         (1,1)   ChannelFlowCorrelation
                solenoidal  (1,1)   logical = true % flag to apply solenoidal constraint
                noslip      (1,1)   logical = true % flag to apply wall boundary constraint
                posdef      (1,1)   {mustBeInteger,mustBeNonnegative} = 0 % maximum iterations for positive definite least squares minimisation
                pgtol       (1,1)   double = 1e-6 % tolerance for objective gradient convergence
            end
            n_basis         = obj.n_basis(1);
            n_x2            = obj.n_x(3);
            n_x3            = obj.n_x(4);
            usegpu          = true;%gpuDeviceCount() > 0;

            %% evaluate spline basis at grid collocation points
            B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
            B1x1_grid       = obj.splinebasis(obj.x1vec, 1); % first derivative at grid points
            B0x1_wall       = obj.splinebasis(obj.xwall, 0); % zeroth derivative at wall
            B1x1_wall       = obj.splinebasis(obj.xwall, 1); % first derivative at wall
            % augment basis to form an invertible matrix B0_xtra
            % which specifies spline coefficients in terms of end point
            % gradients and interior knot values
            x1xtra          = sort([obj.x1vec, mean(obj.x1vec([1 2])), mean(obj.x1vec([end-1,end]))]);
            B0_xtra         = obj.splinebasis(x1xtra, 0); % zeroth derivative 
            B1_xtra         = obj.splinebasis(x1xtra, 1); % first derivative
            B0_xtra3        = blkdiag(B0_xtra, B0_xtra, B0_xtra);
            B0_xtra3_inv    = full(inv(B0_xtra3));

            % integrate over knot points to formulate continuity constraint
            B1_int          = B0x1_grid(2:end,:) - B0x1_grid(1:end-1,:);
            B0_int          = zeros(obj.n_x(1)-1, obj.n_basis(1));
            for m = 1 : obj.n_x(1)-1
                xfine       = linspace(obj.x1vec(m), obj.x1vec(m+1), 21);
                Bfine       = obj.splinebasis(xfine, 0);
                B0_int(m,:) = trapz(xfine, Bfine, 1);
            end

            %% solve for pair distribution function
            % evaluate pair distribution in x2 direction and x3 direction
            % rdf_yz should be separable as rdf_yz = rdf_y .* rdf_z
            RDF_yz          = obj.RDF_yz{1}/obj.nPairsAdded;
            rdf_y_grid      = ifft(RDF_yz(:,1), [], 1, 'symmetric');
            rdf_z_grid      = ifft(RDF_yz(1,:), [], 2, 'symmetric');
            rdf_yz          = rdf_y_grid .* rdf_z_grid;
            %rdf_yz          = ifft2(RDF_yz, 'symmetric');
            
            CtC             = obj.CtC_cospectrum{1} / sqrt(obj.nPairsAdded); %sqrt(obj.nPairsAdded / 2);
            CtC3            = blkdiag(CtC, CtC, CtC);

            % find RDF in x direction
            B0B0_int        = zeros(obj.n_basis(1), obj.n_basis(1));
            xfine           = refine(obj.x1vec, 4);% refine grid 2^N times
            Bfine           = obj.splinebasis(xfine', 0);
            for i = 1 : obj.n_basis(1)
                for j = 1 : obj.n_basis(1)
                    B0B0_int(i,j)=trapz(xfine, Bfine(:,i).*Bfine(:,j), 1);
                end
            end
            rdf_xx_alpha    = (B0B0_int \ obj.CtY_rdf_xx{1} / B0B0_int) / obj.nPairsAdded;
            rdf_xx_grid     = B0_xtra * rdf_xx_alpha * B0_xtra';
            [rdf_x_grid,sig]= svds(rdf_xx_grid, 1, 'largest');
            rdf_x_grid      = rdf_x_grid * sqrt(sig);

            % find nearest positive definite solution for RDF in x direction
            %rdf_xx_alpha    = CtC \ (obj.CtY_rdf_xx{1} / CtC);
            %rdf_xx_grid     = B0_xtra * rdf_xx_alpha * B0_xtra';
            %[Q,lamX]        = eig(1/2*(rdf_xx_grid+rdf_xx_grid'));
            %lamX            = diag(lamX);
            %[maxeig,imax]   = max(lamX);
            %rdf_x_grid      = Q(:,imax) * sqrt(maxeig);
            
            %% solve for pair-density weighted cospectrum subject to wall boundary condition only
            CtY_cospectrum  = obj.CtY_cospectrum{1}; %#ok<*PROPLC> 
            % fix permutation error arising from wrong definition in addTrainingData
            %CtY_cospectrum  = permute(conj(CtY_cospectrum), [1 4 3 2 5 6]);
            % no slip constraint constraint at wall
            P_wall          = blkdiag(B0x1_wall, B0x1_wall, B0x1_wall);
            % solve for cospectrum
            %Q_wall          = null(full(P_wall));
            %Ctilde          = CtC3 * Q_wall;
            %Ctilde_inv      = B0_xtra3 * Q_wall * pinv(Ctilde);
            Ctilde_inv      = B0_xtra3 / CtC3;
            % solve for cospectrum on regular grid coefficients
            CtY_cospectrum  = reshape(CtY_cospectrum, [3*n_basis 3*n_basis n_x2 n_x3]);
            grid_cospectrum = pagemtimes(Ctilde_inv, pagemtimes(CtY_cospectrum, Ctilde_inv'));
            clear CtY_cospectrum;

            %% correct cospectrum for pair density 
            fprintf('correcting cospectrum for pair density function...\n');
            % fourier transform to physical space
            grid_covariance = ifft(ifft(grid_cospectrum, [], 3), [], 4, 'symmetric');
            % correct for pair density in x2 and x3 directions, assuming
            % separable form of weighting function
            grid_covariance = grid_covariance ./ reshape(rdf_y_grid, [1 1 n_x2 1]);
            grid_covariance = grid_covariance ./ reshape(rdf_z_grid, [1 1 1 n_x3]);
            %grid_covariance = grid_covariance ./ shiftdim(rdf_yz, -2);
            % correct for pair density in x1-x1' plane
            %grid_covariance = grid_covariance ./ repmat(rdf_x_grid(:),[3 1]);
            %grid_covariance = grid_covariance ./ repmat(rdf_x_grid(:),[3 1])';
            % extract variance at x2=0,x3=0 of each component
            grid_variance       = diag(grid_covariance(:,:,1));

            %% estimate noise variance
            % noise-contaminated variance estimate from single-point statistics
            % fit Reynolds stress without boundary conditions
            obj.fitReynoldsStress(1e-14,false);
            grid_variance_noisy = obj.reynoldsStress([1;0;0]*x1xtra);
            grid_variance_noisy = [grid_variance_noisy(:,1,1); grid_variance_noisy(:,2,2); grid_variance_noisy(:,3,3)];
            mean_noise_var      = mean(grid_variance_noisy - grid_variance);
            fprintf('average noise: %g\n', mean_noise_var);
            obj.noiseVariance   = max(0, mean_noise_var);
            % fit Reynolds stress with boundary conditions
            obj.fitReynoldsStress(1e-14, true);
            
            %% improve variance estimate
            % single point statistic has better statistical confidence, but
            % is contaminated by noise. update the covariance with a (noise
            % corrected) estimate of the variance
            grid_variance_target= max(0, grid_variance_noisy - obj.noiseVariance);
            if posdef
                for m = 1 : size(grid_covariance,1)
                    grid_covariance(m,m,1,1) = grid_variance_target(m);
                end
            end
            % fourier transform back
            grid_cospectrum = fft(fft(grid_covariance, [], 3), [], 4);
            clear grid_covariance;

            %% formulate continuity constraint
            % continuity constraint
            fprintf('formulating continuity constraint...\n');
            
            Q_proj          = cell(1, 1, n_x2, n_x3);
            for ik2 = 1 : n_x2
                for ik3 = 1 : n_x3
                    %% define linear constraint upon spline coefficients
                    % solenoidal property ensures coefficients satisfy
                    % alpha_ij (B_j'(x) + 1i*k2*B_j(x) + 1i*k3*B_j(x)) = 0
                    P_solenoidal    = [B1_int, 1i*obj.k2vec(ik2)*B0_int, 1i*obj.k3vec(ik3)*B0_int];
                    % apply additional solenoidal constraint at wall
                    P_solenoidal_w  = [B1x1_grid([1 end],:), 1i*obj.k2vec(ik2)*B0x1_grid([1 end],:), 1i*obj.k3vec(ik3)*B0x1_grid([1 end],:)];
                    %P_solenoidal    = [B1x1_grid, 1i*obj.k2vec(ik2)*B0x1_grid, 1i*obj.k3vec(ik3)*B0x1_grid];
                    
                    % collect boundary conditions
                    P_linear        = [];
                    if noslip
                        P_linear    = P_wall;
                    end
                    if solenoidal
                        P_linear    = [P_linear; P_solenoidal; P_solenoidal_w];
                    end
                    P_linear        = P_linear.';

                    %% skip if no boundary conditions
                    if isempty(P_linear)
                        Q_proj{1,1,ik2,ik3} = full(B0_xtra3);
                        continue;
                    end

                    %% create orthogonal basis for solution on weighted regular grid
                    %P_linear        = inv(B0_xtra3') * P_linear;
                    %P_linear        = inv(weight') * P_linear;
                    [U,sigma,~]     = svd(full(P_linear));
                    % check for linear independence of constraints
                    sigma           = diag(sigma);
                    n_constraint    = find(sigma > eps(sigma(1)), 1, 'last');
                    P_null          = U(:,(n_constraint+1):end);
                    Q_proj{1,1,ik2,ik3} = full(B0_xtra3) * P_null;
                end
            end
            Q_proj          = cell2mat(Q_proj);

            %% ensure mirror symmetry in plane x3=0
            % under the mirror symmetry transformation in x3=0
            %   x1 -> x1, x2 -> x2, x3 -> -x3
            %   x1 -> x1, k2 -> k2, k3 -> -k3
            %    u -> u ,  v -> v ,  w -> -w
            % hence:
            %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
            %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
            % and
            %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
            %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
            %{
            fprintf('enforcing mirror symmetry...\n');
            ik3p            = 1 : n_x3;
            ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
            grid_cospectrum = reshape(grid_cospectrum, [n_basis 3 n_basis 3 n_x2 n_x3]);
            for i = 1 : 3
                for j = 1 : 3
                    flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
                    grid_cospectrum(:,i,:,j,:,ik3p)  = 1/2*(grid_cospectrum(:,i,:,j,:,ik3p) + flipsign * grid_cospectrum(:,i,:,j,:,ik3m));
                end
            end
            grid_cospectrum = reshape(grid_cospectrum, [n_basis*3 n_basis*3 n_x2 n_x3]);
            %}

            %% find nearest positive-definite solution 
            % solution satisfies the boundary conditions and continuity
            % solution is nearest to uiuj_covariance in the least-squares
            % sense, weighted by factor of rho(x,x',y,z)
            fprintf('solving with constraints and positive definite condition...\n');
            tic;
            % choose weights in inverse proportion to statistical
            % uncertainty; 
            %uncertainty     = diag(B0_xtra * (CtC \ B0_xtra'));
            %rho_x           = 1./uncertainty;
            %rho_x           = repmat(rho_x(:), [3 1]);% ./ sqrt(abs(grid_variance(:)));
            rho_x           = repmat(rdf_x_grid(:), [3 1]);% ./ sqrt(abs(grid_variance(:)));
            rho_x           = rho_x / mean(rho_x);
            CtC3B           = CtC3 * B0_xtra3_inv;
            rho_x           = rho_x .* diag(CtC3B)/geomean(abs(eig(CtC3B)));
            % weight rho_x by 1/tke
            %rho_x           = rho_x ./ abs(grid_variance(:));
            rho_xxyz        = reshape(rho_x, [3*n_basis 1 1 1]) ...
                            .*reshape(rho_x, [1 3*n_basis 1 1]) ...
                            .*reshape(rdf_y_grid, [1 1 n_x2 1]) ...
                            .*reshape(rdf_z_grid, [1 1 1 n_x3]);
            rho_xxyz(:,:,1) = sum(rho_xxyz,[3 4]);
            for m = 1 : size(rho_xxyz,1)
                rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,1,1), 'all');
                %rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,:,:), 'all');%Weight02
            end
            % normalise weighting to unit norm
            %rho_xxyz        = rho_xxyz / norm(rho_xxyz,'fro') * numel(rho_xxyz);
            
            % define filter to weight high wavenumbers
            lambdaH         = 0;%0.012;
            [k2mat,k3mat]   = ndgrid(obj.k2vec, obj.k3vec);
            H_filter        = 1 + lambdaH^2*(k2mat.^2 + k3mat.^2);
            H_filter        = shiftdim(H_filter, -2);
            % solve in least squares sense for a positive definite solution
            grid_cospectrum = grid_cospectrum .* H_filter;
            [~,grid_cospectrum] = lsqrdft2(grid_cospectrum, Q_proj, rho_xxyz, posdef, pgtol);
            grid_cospectrum = grid_cospectrum ./ H_filter;
            fprintf('took %0.1f seconds\n', toc);

            %% apply POD filter to ensure consistent energy
            % we re-weight the eigenvalues of all the POD modes to give a
            % total signal energy consistent with unbiased estimate
            target_ke       = sum(grid_variance);
            Rij0            = mean(real(grid_cospectrum), [3 4]);% correlation plane at x2=x3=0
            total_ke        = trace(Rij0);
            fprintf('total signal energy = %g\n', total_ke);
            fprintf('target signal energy= %g\n', target_ke);
            if false% total_ke > target_ke
                %% obtain eigenvalues
                fprintf('signal has excess energy. correcting eigenvalues:\n');
                lambda0    = zeros(3*n_basis,n_x2,n_x3);
                for ik = 1 : n_x2*n_x3
                    lambda0(:,ik) = eig(1/2*(grid_cospectrum(:,:,ik) + grid_cospectrum(:,:,ik)'));
                end
                lambda0     = max(0, real(lambda0));% enforce positive definite condition if not already
                lambda0     = lambda0/(n_x2*n_x3);% renormalise to account for fourier transform weight
                % ensure eigenvalues are positive definite for this calculation
                total_ke_eig= sum(lambda0, 'all');
                fprintf('energy from eigenvalues   = %g\n', total_ke_eig);
                fprintf('error in energy           = %g\n', total_ke_eig - total_ke);

                %% estimate noise level
                objective   = @(N) sum(lambda0.^2./max(eps,lambda0+N), 'all') - target_ke;
                noise0      = mean(lambda0,'all') * (1-target_ke/total_ke);
                noise       = fsolve(objective, noise0);
                if noise<0
                    warning('solver estimated negative noise: %g\n',noise);
                end
                noise       = max(0, noise);%ensure solution is positive
                gain        = lambda0 ./ (lambda0 + noise);
                filtered_ke = sum(gain.*lambda0,'all');
                fprintf('noise level:  %g\n', noise);
                fprintf('max eig:      %g\n', max(lambda0(:)));
                fprintf('mean eig:     %g\n', mean(lambda0(:)));
                fprintf('maximum gain: %g\n', max(gain(:)));
                fprintf('minimum gain: %g\n', min(gain(:)));
                fprintf('average gain: %g\n', mean(gain(:)));
                fprintf('error in KE:  %6.3f%%\n', (filtered_ke-target_ke)/target_ke*100);

                %% update eigenvalues
                for ik = 1 : n_x2*n_x3
                    % we do not re-use lambda0 here because
                    % a) we do not need to
                    % b) the ordering might change if there is numerical instability in eig
                    [Phi,lam]= eig(1/2*(grid_cospectrum(:,:,ik) + grid_cospectrum(:,:,ik)'));
                    lam     = max(0,real(diag(lam)));
                    lam     = lam.^2 ./ max(eps, lam + noise*n_x2*n_x3);
                    grid_cospectrum(:,:,ik) = Phi * diag(lam) * Phi';
                end

                %% obtain eigenvalues
                fprintf('checking solution with corrected eigenvalues:\n');
                lambda0    = zeros(3*n_basis,n_x2,n_x3);
                for ik = 1 : n_x2*n_x3
                    lambda0(:,ik) = eig(1/2*(grid_cospectrum(:,:,ik) + grid_cospectrum(:,:,ik)'));
                end
                lambda0     = max(0, real(lambda0));% enforce positive definite condition if not already
                lambda0     = lambda0/(n_x2*n_x3);% renormalise to account for fourier transform weight
                % ensure eigenvalues are positive definite for this calculation
                total_ke_eig= sum(lambda0, 'all');
                fprintf('energy from eigenvalues   = %g\n', total_ke_eig);
                fprintf('error in energy           = %g\n', total_ke_eig - target_ke);
            end
            
            %% ensure mirror symmetry in plane x3=0
            % under the mirror symmetry transformation in x3=0
            %   x1 -> x1, x2 -> x2, x3 -> -x3
            %   x1 -> x1, k2 -> k2, k3 -> -k3
            %    u -> u ,  v -> v ,  w -> -w
            % hence:
            %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
            %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
            % and
            %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
            %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
            fprintf('enforcing mirror symmetry...\n');
            ik3p            = 1 : n_x3;
            ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
            grid_cospectrum = reshape(grid_cospectrum, [n_basis 3 n_basis 3 n_x2 n_x3]);
            for i = 1 : 3
                for j = 1 : 3
                    flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
                    grid_cospectrum(:,i,:,j,:,ik3p)  = 1/2*(grid_cospectrum(:,i,:,j,:,ik3p) + flipsign * grid_cospectrum(:,i,:,j,:,ik3m));
                end
            end
            grid_cospectrum = reshape(grid_cospectrum, [n_basis*3 n_basis*3 n_x2 n_x3]);

            %% finalise solution
            % transform back to spline coefficient space
            alpha_cospectrum= pagemtimes(grid_cospectrum, B0_xtra3_inv');
            alpha_cospectrum= pagemtimes(B0_xtra3_inv, alpha_cospectrum);
            clear grid_cospectrum;

            % reshape to [n_basis 3 n_basis 3 n_x2 n_x3]
            alpha_cospectrum= reshape(alpha_cospectrum, [n_basis 3 n_basis 3 n_x2 n_x3]);
            % permute to [n_basis n_basis n_x2 n_x 3 3] ordering
            alpha_cospectrum= permute(alpha_cospectrum, [1 3 5 6 2 4]);

            %% evaluate RDF spline coefficients
            RDF_alpha       = pagemldivide(full(CtC), pagemrdivide(obj.CtY_RDF{1}, full(CtC)));            

            %% inverse transform to get two point velocity correlation
            Rij_alpha       = ifft(ifft(alpha_cospectrum, [], 4), [], 3, 'symmetric');
            rdf_alpha       = ifft(ifft(RDF_alpha, [], 4), [], 3, 'symmetric');
            fprintf('|Im(Rij)|= %g\n', norm(imag(Rij_alpha(:))));
            fprintf('|Im(rdf)|= %g\n', norm(imag(rdf_alpha(:))));
            Rij_alpha       = real(Rij_alpha);
            rdf_alpha       = real(rdf_alpha);
            clear alpha_cospectrum RDF_alpha
            
            %% fftshift all quantities
            rdf_yz          = fftshift(rdf_yz);
            Rij_alpha       = fftshift(fftshift(Rij_alpha, 4), 3);
            rdf_alpha       = fftshift(fftshift(rdf_alpha, 4), 3);

            %% evaluate RDF on regular grid
            B0x1_grid         = full(B0x1_grid);
            rdf_grid        = tensorprod(B0x1_grid, rdf_alpha, 2, 2);
            rdf_grid        = tensorprod(B0x1_grid, rdf_grid , 2, 2);
            rdf_xx          = B0x1_grid * rdf_xx_alpha * B0x1_grid';    

            %% evaluate spline coefficients over x2, x3 dimension
            % we need a set of interpolation functions
            %   basis{dim} * alpha_dim(:)
            % that interpolate along each dimension
            B0x2_grid       = obj.splinebasis([0;0;1;0] * obj.x2vec);
            B1x2_grid       = obj.splinebasis([0;0;1;0] * obj.x2vec, [0 0 1 0]);
            B0x3_grid       = obj.splinebasis([0;0;0;1] * obj.x3vec);
            B1x3_grid       = obj.splinebasis([0;0;0;1] * obj.x3vec, [0 0 0 1]);
            B0x2_grid       = full(B0x2_grid{3});% basis function over x2
            B0x3_grid       = full(B0x3_grid{4});% basis function over x3
            B1x2_grid       = full(B1x2_grid{3});% first derivative over x2
            B1x3_grid       = full(B1x3_grid{4});% first derivative over x3
            
            % solve for spline coefficients
            %   B * alpha(:,k) = Rij(:,k) for all k = 1 : n_k
            %   B'* alpha(:,1) = d/dx Rij(:,k)
            % solve along third dimension x2
            % evaluate derivatives
            k2              = reshape(+1i * obj.k2vec, [1 1 n_x2 1]);
            Rij_alpha_dx2   = ifft(k2 .* fft(Rij_alpha,[],3), [], 3);
            Rij_alpha_dx2   = Rij_alpha_dx2(:,:,[1 end],:,:,:);
            basis           = [B0x2_grid; B1x2_grid([1 end],:)];
            Rij_alpha       = mldividen(basis, cat(3, Rij_alpha, Rij_alpha_dx2), 3);
            % solve along fourth dimension x3
            k3              = reshape(+1i * obj.k3vec, [1 1 1 n_x3]);
            Rij_alpha_dx3   = ifft(k3 .* fft(Rij_alpha,[], 4), [], 4);
            Rij_alpha_dx3   = Rij_alpha_dx3(:,:,:,[1 end],:,:);
            basis           = [B0x3_grid; B1x3_grid([1 end],:)];
            Rij_alpha       = mldividen(basis, cat(4, Rij_alpha, Rij_alpha_dx3), 4);
            % save
            obj.alphaR      = reshape(Rij_alpha, [prod(obj.n_basis) 9]);

            %% interpolate coefficients at grid points
            % Rij_alpha is ordered (x1'alpha x1alpha x2alpha x3alpha i j)
            Rij_grid        = tensorprod(B0x3_grid, Rij_alpha, 2, 4); % -> x3 x1'alpha x1alpha x2alpha i j
            Rij_grid        = tensorprod(B0x2_grid, Rij_grid , 2, 4); % -> x2 x3 x1'alpha x1alpha i j
            Rij_grid        = tensorprod(B0x1_grid, Rij_grid , 2, 4); % -> x1alpha x2 x3 x1'alpha i j
            Rij_grid        = tensorprod(B0x1_grid, Rij_grid , 2, 4); % -> x1'alpha x1alpha x2 x3 i j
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
                obj         (1,1) ChannelFlowCorrelation
                correlation (1,1) ChannelFlowCorrelation
            end
            % mean velocity profile training data
            obj.CtY_U = obj.CtY_U + correlation.CtY_U;
            obj.CtC_U = obj.CtC_U + correlation.CtC_U;
            % reynolds stress training data
            obj.CtY_UU = obj.CtY_UU + correlation.CtY_UU;
            obj.CtC_UU = obj.CtC_UU + correlation.CtC_UU;
            % correlation training data
            for i = 1 : obj.n_covar
                obj.CtC_cospectrum{i} = obj.CtC_cospectrum{i} + correlation.CtC_cospectrum{i}; % LHS of least squares fit for correlation for each lag
                obj.CtY_cospectrum{i} = obj.CtY_cospectrum{i} + correlation.CtY_cospectrum{i}; % RHS of least squares fit for correlation for each lag
                obj.CtY_RDF{i}        = obj.CtY_RDF{i}        + correlation.CtY_RDF{i}; % RDF in x1',x1,x2,x3 coordinates for each lag
                obj.CtY_rdf_xx{i}     = obj.CtY_rdf_xx{i}     + correlation.CtY_rdf_xx{i};% RDF in x1',x1 plane for each lag
                obj.RDF_yz{i}         = obj.RDF_yz{i}         + correlation.RDF_yz{i};% RDF in x2-x3 plane for each lag
            end
            obj.nPairsAdded = obj.nPairsAdded + correlation.nPairsAdded;
        end

        %% covariance tensor
        function Rij = covarianceTensor(obj, xp, xq, m, n, deriv, property)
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
            %   deriv   (1,6)   spatial derivative to evaluate = [0 0 0 0 0 0]
            % Output:
            %   R       (3,P,3,Q) covariance between velocity vectors
            arguments
                obj     (1,1) ChannelFlowCorrelation
                xp      (3,:) double
                xq      (3,:) double
                m       (1,1) double {mustBePositive,mustBeInteger} = 1
                n       (1,1) double {mustBePositive,mustBeInteger} = 1
                deriv   (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
                property(1,:) = 'UU'
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
            icorrel     = obj.pairmap(m, n); % index of correlation function

            %% sort by x1,x1' coordinate
            [~,porder]  = sort(xp(1,:));
            [~,qorder]  = sort(xq(1,:));
            
            %% exhaustively index all particle pairs
            [pp,qq]     = ndgrid(porder, qorder);
            pp          = pp(:);
            qq          = qq(:);
            n_pairs     = numel(pp);

            %% iterate over chunks 
            % splitting into smaller chunks allows for parallelisation,
            % cache optimisation and reduced memory footprint
            chunksize   = 4e3; 
            i0          = 1 : chunksize : n_pairs;
            n_chunks    = length(i0);
            Rij_chunks  = cell(n_chunks,1);
            parfor c = 1 : n_chunks
                %% select pairs within chunk
                rng         = i0(c):min(i0(c)+chunksize-1, n_pairs);
                pprng       = pp(rng);
                qqrng       = qq(rng);
                n_xi        = numel(pprng);

                %% evaluate relative coordinates
                % two point correlation obeys the translation similarity
                %   R(x1', x2', x3', x1, x2, x3) 
                %       = R(x1', 0, 0, x1, x2 - x2', x3 - x3') 
                %       = R0(x1', x1, r2, r3)
                x1p         = xp(1,pprng);
                x1          = xq(1,qqrng);
                r2          = xq(2,qqrng) - xp(2,pprng);
                r3          = xq(3,qqrng) - xp(3,pprng);

                %% evaluate spline interpolant
                % find order of derivatives in x1', x1, r2 and r3
                % directions
                deriv4          = [deriv(1), deriv(4), deriv(2)+deriv(5), deriv(3)+deriv(6)];
                % sign of derivative changes because
                %   d/dx2' = -d/dx2
                %   d/dx3' = -d/dx3
                % count # of sign changes and flip sign of result 
                flipsign        = mod(deriv(2)+deriv(3), 2) == 1;
                flipsign        = 1 - 2 * flipsign;

                [~,jmat,smat]   = obj.splinebasis([x1p;x1;r2;r3], deriv4);
                Rij_chunks{c}   = flipsign * reshape(sum(smat .* reshape(obj.alphaR(jmat,:,icorrel), [size(jmat) 9]), 2), [n_xi 9]);
                %Rij_chunks{c}   = zeros(n_xi, 9);
                %for ip = 1 : n_xi
                %    Rij_chunks{c}(ip,:)= flipsign * smat(ip,:) * obj.alphaR(jmat(ip,:), :, icorrel);
                %end
            end

            %% reshape
            Rij         = cell2mat(Rij_chunks);
            % Rij is (n_pairs,9) array, need to convert to (3,P,3,Q) array
            Rij         = reshape(Rij, [P Q 3 3]);
            Rij         = permute(Rij, [3 1 4 2]);

            %% undo sort
            Rij(:,porder,:,qorder) = Rij;
        end

        %% assign correlation function from reference data
        function assign(obj, Rij, Ubar, m, n)
            % assign(Rij, m, n)
            % 
            % assign two-point correlation function to specified data
            % Input:
            %   Rij         (n_x1p,n_x1,n_x2,n_x3,3,3) 
            %       two point correlation tensor
            %   Ubar        (3,n_x1p)   mean velocity profile in wall normal (x1) direction
            %   m           (1,1)       index of first timestep
            %   n           (1,1)       index of second timestep
            arguments
                obj         (1,1)           ChannelFlowCorrelation
                Rij         (:,:,:,:,3,3)   double
                Ubar        (3,:)           double
                m           (1,1)           double {mustBePositive,mustBeInteger} = 1
                n           (1,1)           double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(size(Rij, 1:4) == obj.n_x), 'correlation tensor field must be of size (%d,%d,%d,%d,3,3)', obj.n_x(1), obj.n_x(2), obj.n_x(3), obj.n_x(4));
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
            assert(size(Ubar,2) == obj.n_x(1), 'mean velocity profile should be (3,%d) array', obj.n_x(1));
            icorrel             = obj.pairmap(m, n);

            %% evaluate spline basis 
            % we need a set of interpolation functions
            %   basis{dim} * alpha_dim(:)
            % that interpolate along each dimension
            basis_x1p           = obj.splinebasis([1;0;0;0] * [obj.x1prime, obj.xwall]);
            basis_x1            = obj.splinebasis([0;1;0;0] * [obj.x1vec,   obj.xwall]);
            basis_x2            = obj.splinebasis([0;0;1;0] * obj.x2vec);
            basis_x3            = obj.splinebasis([0;0;0;1] * obj.x3vec);
            basis_ary           = {basis_x1p{1}, basis_x1{2}, basis_x2{3}, basis_x3{4}};

            %% concatenate wall constraints to Rij
            % set no slip boundary condition
            %   Rij(xwall, x1, x2, x3) = 0
            % and
            %   Rij(x1', xwall, x2, x3)= 0
            Rij_size            = size(Rij);
            Rij                 = cat(1, Rij, zeros([obj.n_wall, Rij_size(2:end)]));
            Rij_size            = size(Rij);
            Rij                 = cat(2, Rij, zeros([Rij_size(1) obj.n_wall Rij_size(3:end)]));

            %% solve for spline coefficients
            % B * alpha(:,k) = Rij(:,k) for all k = 1 : n_k
            % solve along first dimension x1'
            alpha_mn            = mldividen(basis_ary{1}, Rij, 1);
            % solve along second dimension x1
            alpha_mn            = mldividen(basis_ary{2}, alpha_mn, 2);
            % solve along third dimension x2
            alpha_mn            = mldividen(basis_ary{3}, alpha_mn, 3);
            % solve along fourth dimension x3
            alpha_mn            = mldividen(basis_ary{4}, alpha_mn, 4);

            %% solve for spline coefficients of mean velocity profile
            % basis is defined on [x1;wall], so have to concatenate zeros
            % to boundary condition
            basis_x1            = full(basis_ary{1});
            alpha_Ubar          = pinv(basis_x1)*[Ubar'; zeros(obj.n_wall,3)];
            
            %% solve spline coefficients for Reynolds stress profile
            n_x1                = size(Rij,1);
            uiuj_var            = zeros(n_x1,3,3);
            ix2                 = find(obj.x2vec==0);
            ix3                 = find(obj.x3vec==0);
            for n = 1 : n_x1
                uiuj_var(n,:,:) = shiftdim(Rij(n,n,ix2,ix3,:,:), 3);
            end
            
            alpha_uu            = pinv(basis_x1)*uiuj_var(:,:);
            alpha_uu            = reshape(alpha_uu, [obj.n_basis(1) 3 3]);

            %% store
            n_alpha             = prod(obj.n_basis);
            alpha_mn            = reshape(alpha_mn, [n_alpha 9]);
            obj.alphaR(:,:,icorrel)   = alpha_mn;
            obj.alphaU          = alpha_Ubar;
            obj.alphaUU         = alpha_uu;
        end
    end

end