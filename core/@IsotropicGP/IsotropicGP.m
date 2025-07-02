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

        % discrete fourier transform version of power spectral density
        n_DFT       (1,1)   double = 0; % size of DFT grid
        x1vec       (1,:)   double = [];% grid points for discrete fourier transform basis
        x2vec       (1,:)   double = [];% 
        x3vec       (1,:)   double = [];
        k1vec       (1,:)   double = [];
        k2vec       (1,:)   double = [];
        k3vec       (1,:)   double = [];
        domain      (1,3)   double = [1 1 1]; % extent of reconstructed domain
        domain_lim  (2,3)   double = [0 0 0; 1 1 1];% limits of reconstructed domain

        % sampling of histogram for two point velocity correlation
        r_edges     (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled with histogram
        rvec        (1,:)   double = [];% centers of bins
        n_r         (1,1)   double = 0; % number of bins for histogram
        RLL         (:,:)   double = [];% longitudinal correlation function pre-evaluated at r_edges
        RNN         (:,:)   double = [];% transverse correlation function pre-revaluated at r_edges

        r_hist      (:,:)   double = 0; % histogram for radial coordinate
        r2_sum      (:,:)   double = 0; % conditional sum for squared distance
        DLL_sum     (:,:)   double = 0; % conditional sum for longitudinal structure function
        DNN_sum     (:,:)   double = 0; % conditional sum for transverse structure function
        SLL_sum     (:,:)   double = 0; % conditional sum for longitudinal velocity sum
        SNN_sum     (:,:)   double = 0; % conditional sum for transverse velocity sum

        % sampling of single point variance
        u_var       (1,1)   double = 0; % estimate of velocity variance
        a_var       (1,1)   double = 0; % estimate of acceleration variance
        au_var      (1,1)   double = 0; % estimate of velocity-acceleration covariance
        u_var_sum   (1,1)   double = 0; % accumulator for velocity variance
        a_var_sum   (1,1)   double = 0; % accumulator for acceleration variance
        au_var_sum  (1,1)   double = 0; % accumulator for velocity-acceleration covariance
        n_var_sum   (1,1)   double = 0; % accumulator for number of samples
    end

    properties (Transient = true)
        % temporary variable for storing energy spectrum Eij_four
        Eij_four    (3,3,:,:,:) double = [];
        Eij_sqrt    (3,3,:,:,:) double = [];% sqrt of Eij_four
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
        %% cosine basis
        %% Reynolds stress
        %% addTrainingData
        %% accumulate training data
        %% apply stationarity constraint
        function makeStationary(obj)
            error('not implemented')
        end
        %% assign correlation function from reference data
        %% fit correlation function to training data
        %% variance
        %% correlation
        %% covariance tensor
        %% build DFT spectrum
        %% interpolate using DFT approximation
        %% evaluate covariance tensor from DFT
        %% evaluate weights at specified points 
        %% reduce feature dimension
    end
end