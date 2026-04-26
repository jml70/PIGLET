classdef BaseGP < matlab.mixin.Copyable
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % BaseGP class
    % 
    % defines the interface for constructing a Gaussian process from
    % scattered velocity data

    properties
        % dimension of the input data
        inputDimension      (1,1)   double  = 3; % space+time dimension of input data
        timeDimension       (1,1)   logical = false; % true if input data is space+time
        spatialDimension    (1,1)   double  = 3; % spatial dimension of input data
        
        % variance of measurement noise
        noiseVariance       (:,1)   double = 0; 
        accNoiseVariance    (:,1)   double = 0;

        % timesteps at which velocity covariance is sampled
        tau                 (1,:)   double = []; % time instants at which data is available
        n_tau               (1,1)   double = 0;
        lags                (1,:)   double = []; % time lags at which covariance is sampled
        n_lags              (1,1)   double = 0; % number of time lags for which covariance is sampled

        % flow properties
        nu                  (1,1)   double = 0; % kinematic viscosity
        flow                (1,1)  = struct(); % optional structure containing flow properties 
        
        % epoch counter
        ensembleSize        (1,1)   double = 1; % default number of ensemble members to generate
        trainingEpoch       (1,1)   double = 0; % epoch for which training data was loaded
        modelEpoch          (1,1)   double = 0; % epoch upon which current model was trained
    end

    methods
        %% constructor
        function obj = BaseGP(tau, spatialDimension)
            % class constructor
            % create an empty BaseGP
            arguments
                tau                 (1,:)   double = 0;  % time lags
                spatialDimension    (1,1)   double = 3;  % spatial dimension of input data
            end

            % time dimension
            obj.tau             = tau;
            obj.n_tau           = length(tau);

            % time lags
            obj.lags            = unique(tau - tau')';
            obj.n_lags          = length(obj.lags);

            % dimension of input data
            obj.spatialDimension = spatialDimension;
            obj.timeDimension    = (obj.n_tau > 1);
            obj.inputDimension   = spatialDimension + 1*obj.timeDimension;
        end
    end

    %% abstract methods
    methods (Abstract)
        % covarianceTensor - evaluate covariance tensor between two sets of points
        K = covarianceTensor(obj, x1, x2, options);

        % generateEnsemble - generate ensemble of flow field realisations
        %ensemble = generateEnsemble(obj, pos, vel, n_paths, vel_mean, K_inv);
                
        % designMatrixProduct - evaluate velocity field at given points from weights
        %u = designMatrixProduct(obj, w, x)

        % addEnsembleTrainingData - add ensemble of realisations to training data
        %addEnsembleTrainingData(obj, pos, vel, weights, meanWeights)

        % dataObjective - objective function for training data
        %[f, g] = dataObjective(obj, w, pos, vel, acc, options)

        % accumulate - accumulate training data across many realisations of class
        %accumulate(obj, other)
    end
end