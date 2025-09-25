classdef IncompressibleGP < BaseGP
    properties
        kernelScale       % Length scale
        centers           % [3 x M] kernel centers
        L_w               % Lower Cholesky factor of prior covariance (3M x 3M)
        meanWeights       % Mean weights (3M x 1)
        dataX = {}        % Cell array of positions (3 x N_t)
        dataV = {}        % Cell array of velocities (3 x N_t)
        useGPU          (1,1) logical = false % use GPU acceleration during training
        verbose         (1,1) logical = false; % enable verbose output for debugging
    end

    methods
        function obj = IncompressibleGP(centers, ell, sigma2)
            % Constructor for IncompressibleGP
            arguments
                centers     (3,:)   double % [3 x M] kernel centers
                ell         (1,1)   double {mustBePositive} = 1.0 % kernel length scale
                sigma2      (1,1)   double {mustBeNonnegative} = 0.01^2 % noise variance
            end

            % initialise base class
            obj             = obj@BaseGP(0, 3); % No time dimension, spatial dimension = 3
            % initialise properties
            M               = size(centers, 2);
            obj.centers     = centers;          % [3 x M]
            obj.kernelScale = ell;
            obj.noiseVariance = sigma2;
            obj.meanWeights = zeros(3*M, 1);    % Mean weights
            % Initial Cholesky factor
            obj.L_w = eye(obj.spatialDimension * M);   
        end
    end
end
