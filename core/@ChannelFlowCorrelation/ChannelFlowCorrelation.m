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
        
        %% Reynolds stress
        
        %% reset training data for mean flow
        
        %% reset training data for variance
        
        %% reset training data for two-point correlation
        
        %% add training data for mean flow
        
        %% add training data
        
        %% fit mean flow to training data
        
        %% fit reynolds stresses to training data
        
        %% fit correlation function
        
        %% accumulate
        
        %% covariance tensor
        
        %% assign correlation function from reference data
        
    end

end