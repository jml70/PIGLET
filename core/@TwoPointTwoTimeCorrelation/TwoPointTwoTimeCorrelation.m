classdef TwoPointTwoTimeCorrelation < TwoPointCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % TwoPointTwoTimeCorrelation base class
    % 
    % defines the interface for constructing a two point, two-time
    % correlation
    properties
        tau         (1,:)   double = [];% timesteps at which two-time velocity correlation is sampled
        lags        (1,:)   double = [];% time lags at which two-time correlation is evaluated
        n_tau       (1,1)   double = 0;
    end

    %% constructor
    methods
        function obj = TwoPointTwoTimeCorrelation(tau)
            % default arguments
            arguments
                tau         (1,:)   double = 1 % time lags
            end

            % base class constructor
            n_tau       = length(tau);
            obj         = obj@TwoPointCorrelation(3, n_tau);
            obj.tau     = tau;
            obj.n_tau   = n_tau;

            % number of isotropic correlation / covariance functions
            % for two-time correlation at uniform time lags tau = 1 : M
            % there are 2M-1 possible time separations
            % there are longitudinal/transverse correlations for each pair
            M           = n_tau;
            lag_ij      = obj.tau - obj.tau';
            tau_i       = ones(M,1) * obj.tau;
            tau_j       = tau_i';
            [obj.lags,ind,pairmap] = unique(lag_ij);
            obj.pairmap = reshape(pairmap, [M M]);
            obj.pairs   = [tau_i(ind), tau_j(ind)];
            obj.n_covar = length(obj.lags); % ==2M-1?
        end
        
        %% covarianceTensor
        %% covarianceInnerProduct
        %% interpolate
        %% makeStationary
        %% whitenInput
        white = whitenInput(obj, L, input, threshold);
    end
end