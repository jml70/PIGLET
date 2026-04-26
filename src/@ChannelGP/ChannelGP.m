classdef ChannelGP < BaseGP
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % ChannelGP
    % extends BaseGP
    % 
    % a class to construct a Gaussian process model with streamwise (x2) and 
    % spanwise (x3) homogeneous covariance, and wall-normal (x1) inhomogeneity
    % 
    % The flow field is represented in terms of Fourier features for the 
    % homogeneous directions, and spline basis functions for the inhomogeneous
    % wall-normal direction.
    properties
        % coordinate system for covariance model
        r1vec           (1,:)   double = [];% coordinate for wall normal direction
        r2vec           (1,:)   double = [];% streamwise coordinate
        r3vec           (1,:)   double = [];% spanwise coordinate 
        xwall           (1,:)   double = [];% wall position
        n_r             (1,3)   double = [0 0 0]; % number of grid points in (x1,r2,r3) directions   
        n_wall          (1,1)   double = 0; % number of wall boundary conditions
        domain          (1,3)   double = [1 2*pi 2*pi];         % size of domain covered by grid
        domain_lim      (2,3)   double = [0 -pi -pi; 1 pi pi];  % limits of domain covered by grid
        nufft_tolerance (1,1)   double = 1e-9 % tolerance for calculation of nonuniform FFT

        % spline basis for wall-normal direction
        splineorder     (1,1)   double  = 3;  % spline order, cubic spline = 3
        knots           (1,:)   double  = []; % knots vector for spline basis
        n_knots         (1,1)   double  = 0; % number of knots
        n_basis         (1,1)   double  = 0; % number of spline basis functions

        % wavenumber coordinate axes for covariance model
        k2vec           (1,:)   double = []; % wavenumber axis in x2 direction
        k3vec           (1,:)   double = []; % wavenumber axis in x3 direction
        n_k2            (1,1)   double = 1;  % size of k2 wavenumber axis (always odd)
        n_k3            (1,1)   double = 1;  % size of k3 wavenumber axis (always odd)
        % coordinate system for training data (and evaluated data)
        x1vec           (1,:)   double = [];
        x2vec           (1,:)   double = [];
        x3vec           (1,:)   double = [];
        n_x             (1,:)   double = [0 0 0];   % size of training data

        % mean velocity profile and Reynolds stresses from spline fitting
        n_train_U       (1,1)   double = 0; % number of particles added to train mean velocity profile
        n_train_UU      (1,1)   double = 0; % number of particles added to train Reynolds stress profile
        alphaU          (:,3)   double = 0; % spline coefficients for mean velocity profile
        alphaUU         (:,3,3) double = 0; % spline coefficients for velocity variance
        alphaRho        (:,1)   double = 0; % number density of particles in training dataset
        CtY_U           (:,3)   double = 0; % RHS of least squares fit for mean flow
        CtY_UU          (:,3,3) double = 0; % RHS of least squares fit for Reynolds stress
        CtC_U           (:,:)   double = 0; % LHS of least squares fit for mean flow
        CtC_UU          (:,:)   double = 0; % LHS of least squares fit for Reynolds stress

        % mean of Spline/Fourier coefficients of training data
        meanWeight      (:,3,:,:) double = 0; % weights for mean flow
        meanWeightSum   (:,3,:,:) double = 0; % accumulator for average weights
        nWeightSum      (1,1)     double = 0; % number of weight samples accumulated

        % noise model
        CtY_noise       (3,1)   double = [0;0;0]; % RHS of noise model
        CtC_noise       (:,:)   double = 1; % LHS of noise model
        n_train_noise   (1,1)   double = 0; % number of data points used to train noise observations

        % covariance tensor, sampled on mixed Physical/Fourier space grid
        kernelFactor   (:,:,:,:) = 0;       % factorisation of the kernel H_k = L_k*L_k' in Fourier/Spline space
        R_phys_four   (:,3,:,3,:,:,:) double=0; % Physical/Fourier space representation of masked training data
        MaskInducingPoints (1,1)    logical = true;% flag to mask inducing points during training
        Solenoidal      (1,1)       logical = true; % flag to use solenoidal constraint during training
        NoSlipBC        (1,1)       logical = false; % apply no-slip boundary condition in x1
        PeriodicBC      (1,1)       logical = false; % apply periodic boundary condition in x1
        
        uiuj_train      (:,3,3)     double = 0; % Reynolds stress profile from training data
        rho_train_x2    (1,:)       double = 1; % spatial bias of Fourier training data in x2 direction
        rho_train_x3    (1,:)       double = 1; % spatial bias of Fourier training data in x3 direction
        n_train_hyper   (1,1)       double = 0; % number of training examples provided
    end

    properties (Constant)
        ensembleSupport (1,1)   logical = true; % model supports ensemble generation
    end

    methods
        %% constructor
        function obj = ChannelGP(x1, x2, x3, xwall, tau, options)
            % default arguments
            arguments
                x1          (1,:)   double
                x2          (1,:)   double
                x3          (1,:)   double
                xwall       (1,:)   double = []
                tau         (1,:)   double = 0
                options.Solenoidal = true; % flag to use solenoidal constraint during training
                options.NoSlipBC   = true; % apply no-slip boundary condition
            end

            %% base class constructor
            obj         = obj@BaseGP(tau);

            %% constraints on kernel
            obj.Solenoidal=options.Solenoidal;
            obj.NoSlipBC = options.NoSlipBC;

            %% create coordinate system
            obj.makeGrid(x1, x2, x3, xwall);
            obj.ensembleSize = 3*obj.n_basis; % default number of conditional paths

            %% initialise memory
            obj.resetMeanTrainingData();
            obj.resetVarianceTrainingData();
            obj.resetKernelTrainingData(obj.trainingEpoch);
        end
    end

end