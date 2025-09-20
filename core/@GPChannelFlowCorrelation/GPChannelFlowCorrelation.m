classdef GPChannelFlowCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % GPChannelFlowCorrelation
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for turbulent channel flow
    %
    properties
        % flow properties
        nu              (1,1)   double = 0; % kinematic viscosity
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
        % covariance tensor, represented as spline coefficients in physical
        % space, sampled on x2vec, x3vec
        Rij_four        (:,3,:,3,:,:,:) = 0  % Fourier space representation (x1,i,x1',j,k2,k3)
        % Fourier coefficients of training data
        MaskInducingPoints (1,1)    logical = true;% flag to mask inducing points during training
        meanWeight      (:,3,:,:)   double = 0; % weights for mean flow
        meanWeightSum   (:,3,:,:)   double = 0; % accumulator for average weights
        Rij_train_four  (:,3,:,3,:,:,:) double=0; % Fourier coefficients
        uiuj_train      (:,3,3)     double = 0; % Reynolds stress profile from training data
        rho_train_x2    (1,:)       double = 1; % spatial bias of Fourier training data in x2 direction
        rho_train_x3    (1,:)       double = 1; % spatial bias of Fourier training data in x3 direction
        n_train_hyper   (1,1)       double = 0; % number of training examples provided
        % noise model
        CtY_noise       (3,1)       double = [0;0;0]; % RHS of noise model
        CtC_noise       (:,:)       double = 1; % LHS of noise model
        n_train_noise   (1,1)       double = 0; % number of data points used to train noise observations
        % epoch counter
        trainingEpoch   (1,1)       double =-1; % epoch for which training data was loaded
        modelEpoch      (1,1)       double =-1; % epoch upon which current model was trained
        % debugging: cross-correlation tensor between reconstruction and
        % ground truth
        Gij_four        (:,3,:,3,:,:,:) double = 0; % transfer function between ground truth and reconstruction
        Rij_xcorr_four  (:,3,:,3,:,:,:) double = 0; % cross-correlation between ground truth and reconstruction
        n_xcorr         (1,1)       double = 0
    end
    properties (Transient = true)
        % temporary variable for storing sqrt of Rij_four
        Rij_four_sqrt   (:,:,:,:) double = [];
    end

    methods
        %% constructor
        function obj = GPChannelFlowCorrelation(x1, x2, x3, xwall, tau)
            % default arguments
            arguments
                x1          (1,:)   double
                x2          (1,:)   double
                x3          (1,:)   double
                xwall       (1,:)   double = []
                tau         (1,:)   double = 0
            end

            %% base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);

            %% create coordinate system
            obj.makeGrid(x1, x2, x3, xwall);

            %% initialise memory
            obj.resetMeanTrainingData();
            obj.resetVarianceTrainingData();
            obj.resetKernelTrainingData(obj.trainingEpoch);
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
        %[Rij_grid, rdf_grid, rdf_yz, rdf_xx] = fitResolvent(obj, ngrid, niter, nu);

        %% accumulate
        
        %% covariance tensor
        
        %% assign correlation function from reference data
        %Rij_grid = updateHyper(obj, options);
    end

end