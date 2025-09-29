classdef IsotropicGP < BaseGP
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicGP
    % extends BaseGP
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        kappa       (1,:)   double = [];% wavenumber coordinate for basis functions
        n_kappa     (1,:)   double = 0; % number of wavenumber coordinates
        theta_U     (:,:)   double = 0; % hyperparameters for transverse correlation function of velocity
        kernelType  (1,:)   char = 'gaussian'; % type of basis function for kernel

        % grid for mean flow
        x1vec       (1,:)   double = [];% grid points for x1 direction
        x2vec       (1,:)   double = [];% 
        x3vec       (1,:)   double = [];
        n_x         (1,3)   double = [0 0 0]; % number of grid points in (x1,x2,x3) directions
        U_mean      (:,:,:,3) double = []; % mean velocity field on grid points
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
        u_var_sum   (1,1)   double = 0; % accumulator for velocity variance
        n_var_sum   (1,1)   double = 0; % accumulator for number of samples
    end

    properties (Transient = true)
        % temporary variable for storing energy spectrum Eij_four
        Eij_four    (3,3,:,:,:) double = [];
        Eij_sqrt    (3,3,:,:,:) double = [];% sqrt of Eij_four
    end

    methods
        %% constructor
        function obj = IsotropicGP(r_edges, tau, kappa, kernelType)
            % default arguments
            arguments
                r_edges     (1,:)   double {mustBeNonnegative,issorted(r_edges,'strictascend')}   
                tau         (1,:)   double = 0; % time coordinates for input data
                kappa       (1,:)   double = []
                kernelType  (1,:)   char = 'gaussian'; % type of basis function for kernel
            end

            assert(isscalar(tau), 'only single time correlation is supported')
            % base class constructor
            obj         = obj@BaseGP(tau, 3);

            % specify radial coordinate system for bins 
            assert(r_edges(1) == 0, 'first radial bin must be zero')
            obj.r_edges = r_edges;
            obj.rvec    = 1/2*(r_edges(2:end)+r_edges(1:end-1));
            obj.n_r     = length(obj.rvec);
            
            % define wavenumber coordinate
            obj.kappa   = kappa;
            obj.n_kappa = length(kappa);

            % specify kernel type
            if ~ismember(kernelType, {'sinc', 'gaussian'})
                error('kernel type %s not recognised', kernelType);
            end
            obj.kernelType = kernelType;
        end
    end
end