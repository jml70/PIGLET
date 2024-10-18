classdef SpectralChannelFlowCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % SpectralChannelFlowCorrelation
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
        domain      (1,4)   double = 2*pi*[1 1 1 1];%domain size 
        n_x         (1,4)   double = 0; % number of break points in (x1',x1,x2,x3) directions   
        n_wall      (1,1)   double = 0; % number of wall boundary conditions
        % mean velocity profile U(x1')
        alphaU      (:,3)   double = [];% spline coefficients for mean velocity profile
        CtY_U       (:,3)   double = [];% RHS of least squares fit for mean flow
        CtC_U       (:,:)   double = [];% LHS of least squares fit for mean flow
        % two point correlation Rij(x1',x1,x2,x3)
        alphaR      (:,9,:) double = [];% spline coefficients for two point correlation function
        % fourier transform of two point correlation Rij^(kx1', kx1, k2, k3)
        k1vec       (1,:)           double = []     % wavenumber axis for x1 and x1' direction 
        k2vec       (1,:)           double = []     % wavenumber axis for x2 direction
        k3vec       (1,:)           double = []     % wavenumber axis for x3 direction
        RDF_dft     (:,:,:,:)       double = 0;     % discrete fourier transform of pair distribution function     
        Rij_dft     (:,:,:,:,:,:)   double = 0;     % discrete fourier transform of two point correlation
        nPairsAdded (1,1)           double = 0;     % number of pairs added as training data
    end

    methods
        %% constructor
        function obj = SpectralChannelFlowCorrelation(x1, x2, x3, xwall, tau)
            % default arguments
            arguments
                x1          (1,:)   double
                x2          (1,:)   double
                x3          (1,:)   double
                xwall       (1,:)   double
                tau         (1,:)   double = 0
            end

            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);
            % hack to ensure uniform grid spacing
            dx          = [mean(diff(x1)) mean(diff(x1)) mean(diff(x2)) mean(diff(x3))];
            obj.n_x     = [length(x1) length(x1) length(x2) length(x3)];
            assert(all(mod(obj.n_x,2)==1), 'all grid dimensions x1, x2, x3 must have odd number of elements')
            obj.domain  = dx .* obj.n_x;
            x1          = x1(1) + (0:obj.n_x(1)-1)/obj.n_x(1)*obj.domain(1);
            x2          = x2(1) + (0:obj.n_x(2)-1)/obj.n_x(3)*obj.domain(3);
            x3          = x3(1) + (0:obj.n_x(3)-1)/obj.n_x(4)*obj.domain(4);
            % initialise coordinate vectors
            obj.x1prime = x1;
            obj.x1vec   = x1;
            obj.x2vec   = x2;
            obj.x3vec   = x3;
            obj.xwall   = sort(xwall, 'ascend');
            obj.n_wall  = length(xwall);

            % define wavenumber axes
            [~,obj.k1vec,obj.k2vec,obj.k3vec] = ...
                nufft3grid(0, [0 0 0], obj.n_x([1 3 4]), obj.domain([1 3 4]));

            %% define knot vector for spline interpolation
            k           = obj.splineorder+1;
            obj.knots   = {augknt(sort([xwall, x1]),k), augknt(sort([xwall, x1]),k), augknt(x2,k), augknt(x3,k)};
            % number of spline basis functions
            obj.n_knots = cellfun(@(x) length(x), obj.knots);
            obj.n_basis = obj.n_knots - k; 
            obj.basisDimension=4;
            % number of spline coefficients
            n_alpha     = prod(obj.n_basis);
            
            %% allocate memory for fitting of mean flow
            % the coefficients alphaU(:,i) correspond to mean flow profile
            % for U_i(x1') (nominally, U_1(x1') = U_3(x1') = 0)
            obj.alphaU    = zeros(obj.n_basis(1), 3);
            obj.CtC_U     = zeros(obj.n_basis(1), obj.n_basis(1));
            obj.CtY_U     = zeros(obj.n_basis(1), 3);
        end

        %% Reynolds decomposition
        function [uprime, ubar] = reynolds(obj, x, u, m)
            % reynolds(x, u, m)
            % evaluate the velocity fluctuation and mean flow
            %   u'(x,t) = u(x,t) - E[u]
            %   Ubar(x) = E[u]
            % for feature index m
            % 
            % Input:
            %   x       (3,n_x) spatial coordinate of data
            %   u       (3,n_x) velocity
            %   m       (1,1)   index of feature
            % Output:
            %   u'      (3,n_x) velocity fluctuation
            %   Ubar    (3,n_x) mean velocity at positoin x
            arguments
                obj     (1,1)   SpectralChannelFlowCorrelation
                x       (3,:)   double
                u       (3,:)   double
                m       (1,1)   double {mustBeInteger,mustBePositive} = 1
            end
            n_points    = size(x,2);
            assert(size(u,2) == n_points, 'x and u must be the same size');
            assert(m <= obj.featureDimension, 'm should be integer in range [1,%d]', obj.featureDimension);
            
            %% find mean velocity U1(x1')
            basis       = obj.splinebasis(x(1,:), 0);
            U_x         = basis * obj.alphaU;
            % U_x is of size (n_points,3)

            %% reynolds decomposition
            ubar        = U_x.'; % 3 x n_points
            uprime      = u-ubar;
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
                obj     (1,1)   SpectralChannelFlowCorrelation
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
                B0              = obj.splinebasis(xp_t{m}(1,:), 0);
                % 
                obj.CtC_U       = obj.CtC_U + B0.' * B0;
                obj.CtY_U(:,2)  = obj.CtY_U(:,2) + B0.' * up_t{1}(2,:).';
            end
        end

        %% add training data using spectral method
        function addTrainingData(obj, position, velocity, particleID)
            % addCorrelationTrainingData(position, velocity, particleID)
            % adds training data to build a two point correlation function
            % using spectral method
            %
            % correlation is built from all possible pairs of points 
            %   position{m}(:,p)   and position{n}(:,q) 
            % and their associated features
            %   velocity{m}(:,p)   and position{n}(:,q)
            % at times 
            %   m = obj.tau(i) and n = obj.tau(j)
            % where
            %   p = 1..P(m)    and q=1..P(n)
            %   p != q
            % Input:
            %   xp_t    (1,:)   cell
            %       3D spatial coordinates of P scattered data points
            %       contains (3,P(m)) double arrays of coordinates
            %   up_t    (1,:)   cell
            %       3D velocity data sampled at each point p and lag m
            %           (obj.lags(m), xp_t{m}(:,p))
            arguments
                obj         (1,1)   SpectralChannelFlowCorrelation
                position    (1,:)   cell
                velocity    (1,:)   cell
                particleID  (1,:)   cell
            end
            M       = obj.featureDimension;
            assert(M == 1, 'SpectralChannelFlowCorrelation.addTrainingData only implemented for M=1');
            
            % xp_t must be right size
            assert(size(position,2) == obj.featureDimension, 'position must be a cell vector [1,%d]', M);
            assert(size(velocity,2) == obj.featureDimension, 'velocity must be a cell vector [1,%d]', M);
            assert(size(particleID,2)==obj.featureDimension, 'particleID must be a cell vector [1,%d]', M);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),position)), 'position must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),velocity)), 'velocity must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)isvector(x),particleID)), 'particleID must be a cell array of 1 x P(m) vector');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,position)), 'position must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,velocity)), 'velocity must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), position);
            for m = 1 : M
                assert(size(velocity{m}  , 2) == P(m), 'size(velocity{%d}) must match size(position{%d})', m, m);
                assert(size(particleID{m}, 2) == P(m), 'size(position{%d}) must match size(position{%d})', m, m);
            end

            %% evaluate velocity fluctuation
            for m = 1 : M
                velocity{m}     = obj.reynolds(position{m}, velocity{m}, m);
            end

            %% sort particles in x1 direction
            % this accelerates memory accesses later
            for m = 1 : M
                [~,order]   = sort(position{m}(1,:));
                position{m}     = position{m}(:, order);
                velocity{m}     = velocity{m}(:, order);
                particleID{m}   = particleID{m}(1, order);
            end

            %% evaluate NUDFT 
            nx              = obj.n_x([1 3 4]);
            domain          = obj.domain([1 3 4]);
            x_p             = position{1}.'; % P x 3

            weights         = ones(1,P);
            % evaluate wp_dft = w_p exp(-1i*kx*x_p - 1i*ky*y_p - 1i*kz*z_p)
            wp_dft          = nufft3grid(weights, x_p, obj.n_x([1 3 4]), obj.domain([1 3 4]));
            % evaluate wq_dft = w_p exp(-1i*kx*x_p + 1i*ky*y_p + 1i*kz*z_p)
            wq_dft          = conj(wp_dft);
            % evaluate up_dft = u_p w_p exp(-1i*kx*x_p - 1i*ky*y_p - 1i*kz*z_p)
            up_dft          = zeros(obj.n_x(1), obj.n_x(3), obj.n_x(4), 3);
            for i = 1 : 3
                up_dft(:,:,:,i) = nufft3grid(velocity{1}(i,:).*weights, x_p, nx, domain);
            end
            uq_dft          = conj(up_dft);
            % reshape
            wp_dft          = reshape(wp_dft, [obj.n_x(1) 1 obj.n_x(3) obj.n_x(4)]);
            wq_dft          = reshape(wq_dft, [1 obj.n_x(1) obj.n_x(3) obj.n_x(4)]);
            up_dft          = reshape(up_dft, [obj.n_x(1) 1 obj.n_x(3) obj.n_x(4) 3 1]);
            uq_dft          = reshape(uq_dft, [1 obj.n_x(1) obj.n_x(3) obj.n_x(4) 1 3]);

            %% identify particle pairings with self
            idx_self        = rangesearch(particleID{1}(:), particleID{1}(:), 0);
            n_duplicates    = cellfun(@(x) numel(x), idx_self);
            i0              = repelem(1:P, n_duplicates);
            i1              = cell2mat(idx_self');
            n_duplicate_pairs=numel(i0);
            assert(all(particleID{1}(i0) == particleID{1}(i1)), 'failed to find self pairings')

            %% accumulate pair density
            % find fourier transform of two point position PDF
            RDF_dft         = wp_dft .* wq_dft;
            % find fourier transform of two point velocity correlation
            Rij_dft         = up_dft .* uq_dft; %#ok<*PROPLC> 
            % exclude self interaction term
            RDF_self        = nufft2grid(weights(i0).*weights(i1), [x_p(i0,1), -x_p(i1,1)], obj.n_x([1 1]), obj.domain([1 1]));
            RDF_dft         = RDF_dft - RDF_self;
            for i = 1 : 3
                for j = 1 : 3
                    uiuj        = velocity{1}(i,i0) .* velocity{1}(j,i1) .* weights(i0) .* weights(i1);
                    Rij_self    = nufft2grid(uiuj, [x_p(i0,1), -x_p(i1,1)], obj.n_x([1 1]), obj.domain([1 1]));
                    Rij_dft(:,:,:,:,i,j) = Rij_dft(:,:,:,:,i,j) - Rij_self;
                end
            end
            % number of particle pairs added
            nAdded          = P^2 - n_duplicate_pairs; 
            % accumulate in object
            obj.RDF_dft     = obj.RDF_dft + RDF_dft;
            obj.Rij_dft     = obj.Rij_dft + Rij_dft;
            obj.nPairsAdded = obj.nPairsAdded + nAdded;
        end

        %% fit mean flow to training data
        function fitMeanFlow(obj, lambdaU)
            % fitMeanFlow(lambda)
            %
            % fit correlation function to training data for mean flow
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            arguments
                obj         (1,1)   SpectralChannelFlowCorrelation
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
            % B(x)*alpha = 0 at x=x1(1)
            A_wall          = obj.splinebasis(obj.xwall(1), 0); 
            b_wall          = 0;

            %% solve regularised system with linear equality constraints
            % constrained solution using lsqlineq
            obj.alphaU      = zeros(obj.n_basis(1), 3);
            obj.alphaU(:,2) = lsqlineq(Sigma, obj.CtY_U(:,2), A_wall, b_wall);
        end

        %% fit correlation function to training data
        function [Rij_grid, rdf_grid] = fit(obj, solenoidal)
            % fit()
            %
            % fit two-point correlation function to training data
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            arguments
                obj         (1,1)   SpectralChannelFlowCorrelation
                solenoidal  (1,1)   logical = true
            end
            
            %% check hermetian symmetry
            sym_err     = obj.Rij_dft- permute(conj(obj.Rij_dft), [2 1 3 4 6 5]);
            fprintf('|R_minjpq - R_njmipq| = %g\n', norm(sym_err(:)) / norm(obj.Rij_dft(:)));
            sym_err     = obj.RDF_dft - permute(conj(obj.RDF_dft), [2 1 3 4]);
            fprintf('|P_mnpq - P_nmpq| = %g\n', norm(sym_err(:)) / norm(obj.RDF_dft(:)));
            clear sym_err;

            %% evaluate pair distribution function
            rdf_grid    = ifftn(obj.RDF_dft, 'symmetric');
            
            %% evaluate two point correlation 
            Rij_grid    = ifft(obj.Rij_dft, [], 4);
            Rij_grid    = ifft(Rij_grid, [], 3);
            Rij_grid    = ifft(Rij_grid, [], 2);
            Rij_grid    = ifft(Rij_grid, [], 1, 'symmetric');
            % compensate for pair density, assuming uniform seeding
            % distribition in x1 direction
            rdf_x2x3    = mean(rdf_grid, [1 2]);
            Rij_grid    = Rij_grid ./ rdf_x2x3;

            %% shift output
            shift4x         = @(f) fftshift(fftshift(fftshift(fftshift(f,4),3),2),1);
            shift2x         = @(f) fftshift(fftshift(f,4),3);
            rdf_grid        = shift2x(rdf_grid);
            Rij_grid        = shift2x(Rij_grid);
            %Rij_grid        = flip(Rij_grid, 2);
            %rdf_grid        = flip(rdf_grid, 2);

            %% forward transform of corrected spectral coefficients
            R_minj_pq       = fft(fft(fft(fft(Rij_grid,[],4),[],3),[],2),[],1);
            R_minj_pq       = permute(R_minj_pq, [1 5 2 6 3 4]);
            sym_err         = R_minj_pq - permute(conj(R_minj_pq), [3 4 1 2 5 6]);
            % size of R_minj_pq is (n_x1,3,n_x1,3,n_x2,n_x3)
            fprintf('|R_minjpq - R_njmipq| = %g\n', norm(sym_err(:)) / norm(R_minj_pq(:)));
            clear sym_err;
            % enforce Hermetian symmetry
            R_minj_pq       = 1/2*(R_minj_pq + permute(conj(R_minj_pq), [3 4 1 2 5 6]));

            %% apply constraints to cospectrum
            N               = obj.n_x([1 3 4]);
            n_nonneg        = zeros(N(1));
            n_modes         = N(1)*3;
            uiuj_cospectrum = zeros([N(1) N(1) N(2) N(3) 3 3]);
            for p = 1 : N(2)
                for q = 1 : N(3)
                    
                    %% apply solenoidal constraint
                    R_minj          = reshape(R_minj_pq(:,:,:,:,p,q), [N(1)*3 N(1)*3]);
                    if solenoidal
                        %% define incompressibility constraint
                        % POD modes must satisfy mass continuity
                        % u1^(k1,k2,k3)*k1 + u2^(k1,k2,k3)*k2 + u3^(k1,k2,k3) = 0
                        k2              = obj.k2vec(p); 
                        k3              = obj.k3vec(q);
                        P_continuity    = [diag(obj.k1vec), k2*eye(N(1)), k3*eye(N(1))];    
                        % normalise
                        PPt             = diag(P_continuity * P_continuity.');
                        PPt(PPt==0)     = 1;% avoid division by zero
                        P_continuity    = diag(1./sqrt(PPt)) * P_continuity;
                        Q_continuity    = eye(3*N(1)) - P_continuity.'*P_continuity;
                        %% apply
                        R_minj          = Q_continuity' * R_minj * Q_continuity;
                    end

                    %% find eigendecomposition
                    symmetry_error  = R_minj-R_minj';
                    % enforce Hermetian symmetry
                    R_minj          = 1/2*(R_minj + R_minj');
                    [Phi_k1,lambda] = eig(R_minj);
                    lambda          = diag(lambda);
                    % number of nonnegative eigenvalues
                    n_nonneg(p,q)   = nnz(lambda>=0);
                    fprintf('p=%d, q=%d: ', p, q);
                    fprintf(' symmetry error %g; ', norm(symmetry_error)/norm(R_minj));
                    fprintf(' nnz(lambda) = %d out of = %d modes\n',  n_nonneg(p,q), length(lambda));
                    
                    %% project onto positive semi-definite cospectrum
                    lambda_nonneg   = max(0, lambda);
                    R_minj_nonneg   = Phi_k1 * diag(lambda_nonneg) * Phi_k1';

                    %% save
                    R_minj_nonneg   = reshape(R_minj_nonneg, [N(1) 3 N(1) 3]);
                    R_minj_pq(:,:,:,:,p,q) = R_minj_nonneg;
                    
                    %% inverse transform
                    % reshape modes
                    Phi_k1          = reshape(Phi_k1, [N(1) 3 n_modes]);
                    % inverse transform
                    phi_x1          = ifft(Phi_k1, [], 1);
                    % inverse transform    
                    phi_x1          = reshape(phi_x1, [N(1)*3 n_modes]);
                    uiuj_pq         = phi_x1 * diag(lambda_nonneg) * phi_x1';
                    uiuj_pq         = reshape(uiuj_pq, [N(1) 3 N(1) 3]);
                    uiuj_pq         = permute(uiuj_pq, [1 3 5 6 2 4]);
                    uiuj_cospectrum(:,:,p,q,:,:) = uiuj_pq;
                end
            end

            %% inverse transform
%             Rij_grid        = ifft(ifft(ifft(ifft(R_minj_pq,[],6),[],5),[],3),[],1);
%             Rij_grid        = permute(Rij_grid, [1 3 5 6 2 4]);
            Rij_grid        = ifft(ifft(uiuj_cospectrum,[],4),[],3,'symmetric');
            clear uiuj_cospectrum;

        end

        %% covariance tensor
        function Rij = covarianceTensor(obj, xp, xq, m, n)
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
            %   R       (3,P,3,Q) covariance between velocity vectors
            arguments
                obj     (1,1) SpectralChannelFlowCorrelation
                xp      (3,:) double
                xq      (3,:) double
                m       (1,1) double {mustBePositive,mustBeInteger} = 1
                n       (1,1) double {mustBePositive,mustBeInteger} = 1
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
            icorrel     = obj.pairmap(m, n); % index of correlation function

            %% exhaustively index all particle pairs
            [pp,qq]     = ndgrid(1:P, 1:Q);
            pp          = pp(:);
            qq          = qq(:);
            n_pairs     = numel(pp);

            %% iterate over chunks 
            % splitting into smaller chunks allows for parallelisation,
            % cache optimisation and reduced memory footprint
            chunksize   = 5e3; 
            i0          = 1 : chunksize : n_pairs;
            n_chunks    = length(i0);
            Rij_chunks  = cell(n_chunks,1);
            parfor c = 1 : n_chunks
                %% select only pairs with same x1' coordinate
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

                %% change algorithm, depending on size
                [~,jmat,smat] = obj.splinebasis([x1p;x1;r2;r3]);
                Rij_chunks{c} = zeros(n_xi, 9);
                for ip = 1 : n_xi
                    Rij_chunks{c}(ip,:)= smat(ip,:) * obj.alphaR(jmat(ip,:), :, icorrel);
                end
            end

            %% reshape
            Rij         = cell2mat(Rij_chunks);
            % Rij is (n_pairs,9) array, need to convert to (3,P,3,Q) array
            Rij         = reshape(Rij, [P Q 3 3]);
            Rij         = permute(Rij, [3 1 4 2]);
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
                obj         (1,1)           SpectralChannelFlowCorrelation
                Rij         (:,:,:,:,3,3)   double
                Ubar        (3,:)           double
                m           (1,1)           double {mustBePositive,mustBeInteger} = 1
                n           (1,1)           double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(size(Rij, 1:4) == obj.n_x), 'correlation tensor field must be of size (%d,%d,%d,%d,3,3)', obj.n_x);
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
            alpha_Ubar          = pinv(full(basis_ary{1}))*[Ubar'; zeros(obj.n_wall,3)];

            %% store
            n_alpha             = prod(obj.n_basis);
            alpha_mn            = reshape(alpha_mn, [n_alpha 9]);
            obj.alphaR(:,:,icorrel)   = alpha_mn;
            obj.alphaU          = alpha_Ubar;
        end
    end

end