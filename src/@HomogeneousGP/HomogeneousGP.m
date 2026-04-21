classdef HomogeneousGP < BaseGP
    % HomogeneousGP   Gaussian process model for homogeneous turbulence
    % Homogeneous turbulence is modelled as a Gaussian process with 
    % sinusoidal features with a prescribed energy spectral density.

    properties
        % definition of grid in physical space
        x1vec          (1,:)        double = []  % x coordinates of grid points
        x2vec          (1,:)        double = []  % y coordinates of grid points
        x3vec          (1,:)        double = []  % z coordinates of grid points
        domainSize     (1,3)        double = [1,1,1] % size of domain in each direction
        domain         (2,3)        double = [0,0,0;1,1,1] % limits of domain in each direction
        n_x            (1,3)        double = [16,16,16] % number of grid points in each direction
        % definition of grid in wavenumber space
        k1vec          (1,:)        double = []  % wavenumbers in x direction
        k2vec          (1,:)        double = []  % wavenumbers in y direction
        k3vec          (1,:)        double = []  % wavenumbers in z direction
        % energy spectral density
        R00            (3,3)        double = eye(3) % velocity single point variance
        kernelFactor   (3,:,:,:,:)  double = [] % factorisation of energy spectral density tensor
        meanWeights    (3,1,:,:,:)  double = [] % mean of the process weights
        nufft_tolerance (1,1)       double = 1e-9 % tolerance for NUFFT computations
        meanBodyForce   (3,1)       double = [0;0;0] % mean body force per unit mass for Navier-Stokes model
        % accumulators for mean weights and their variance
        meanWeightSum  (3,1,:,:,:)  double = 0; % sum of weights added to training data
        nWeightSum     (1,1)        double = 0; % number of weight samples accumulated
        varWeightSum   (3,3,:,:,:)  double = 0; % covariance of weights added to training data
        nWeightVarSum  (1,1)        double = 0; % number of weight samples accumulated for variance
        % noise model
        CtY_noise       (3,1)       double = [0;0;0]; % RHS of noise model
        CtC_noise       (:,:)       double = 1; % LHS of noise model
        n_train_noise   (1,1)       double = 0; % number of data points used to train noise observations
    end
    properties (Transient)
        weightFormat   (1,1)        double = 1; % 1 = real valued field, 2 = fourier coefficients
    end
    
    methods
        function obj = HomogeneousGP(x1vec, x2vec, x3vec)
            % HomogeneousGP   Construct a HomogeneousGP object
            %
            % Syntax:
            %   obj = HomogeneousGP(x1vec, x2vec, x3vec)
            %
            % Input:
            %   x1vec       (1,n1)   vector of x coordinates of grid points
            %   x2vec       (1,n2)   vector of y coordinates of grid points
            %   x3vec       (1,n3)   vector of z coordinates of grid points
            %
            % Output:
            %   obj         (1,1)   HomogeneousGP object
            arguments
                x1vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x1vec,'strictascend')}
                x2vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x2vec,'strictascend')}
                x3vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x3vec,'strictascend')}
            end

            %% call superclass constructor
            obj@BaseGP(0, 3); % no time dimension for now
            
            %% setup grid
            obj.makeGrid(x1vec, x2vec, x3vec);

            %% initialise zero mean flow and HIT incompressible kernel with unit variance
            U_mean = zeros([obj.n_x, 3]); % n1,n2,n3,3
            obj.setMeanFlow(U_mean);
            [k1m,k2m,k3m] = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
            kmat = cat(4, k1m, k2m, k3m); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3
            k2   = shiftdim(sum(kmat.^2, 4),-2); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)
            kmat = permute(kmat, [4 5 1 2 3]); % 3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)
            kikj = kmat .* permute(kmat, [2 1 3 4 5]); % 3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3)
            
            % incompressible kernel has energy spectral density
            %   Phi_ij(k) = (delta_ij *|k|^2 - k_i k_j) / |k|
            % we store the factorisation of this tensor as
            %   Phi_ij(k) = kernelFactor(:,:,k1,k2,k3) * kernelFactor(:,:,k1,k2,k3)^*
            % where * is conjugate transpose
            obj.kernelFactor= (eye(3).*k2 - kikj) ./ sqrt(k2); % (3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3))
            obj.kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
            % truncate beyond maximum wavenumber
            k2cut  = max(obj.k1vec.^2) + max(obj.k2vec.^2) + max(obj.k3vec.^2);
            obj.kernelFactor(:,:,k2>k2cut) = 0;
            u_var = obj.updateVariance();
            scale = 1 / sqrt(mean(u_var));
            obj.kernelFactor = obj.kernelFactor * scale; % rescale to unit variance
            obj.updateVariance(); % update variance property
        end
    end
end