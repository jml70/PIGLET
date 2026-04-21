function out = predict(obj, query, pos, vel, acc, algorithm, varargin)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   pos         (:,P)   spatial(&temporal) coordinates of P input points 
    %   vel         (3,P)   velocity sampled at each of P input points
    %   acc         (:,P)   acceleration sampled at each of P input points
    %   algorithm   string  algorithm to use, 'Exact', 'MAP', 'Ensemble', 'PoE', 'Kalman'
    %   
    %   additional Name-Value parameter pairs can be passed to specific
    %   algorithms.
    %
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   GPR prediction of feature data at Q query points
    %   uncertainty (3,Q)   uncertainty in reconstruction, if requested
    %   vel_noise   (1,P)   array with estimate of noise on each measured velocity input
    %   vel_noise_var (1,1) mean square noise estimate in velocity input
    %   outlier     (1,P)   array with flag indicating outliers
    %   options     (1,1)   structure containing summary of optional input arguments
    %   ensemble   (1,1)    structure containing ensemble of realisations of the process weights, if requested
    arguments
        obj         (1,1)   BaseGP
        query       (:,:)   double
        pos         (:,:)   double
        vel         (:,:)   double
        acc         (:,:)   double = [] % optional acceleration input
        algorithm   string {mustBeMember(algorithm, {'Exact', 'MAP', 'Ensemble', 'PoE', 'Kalman'})} = 'Exact' % algorithm to use for prediction
    end
    arguments (Repeating)
         varargin
     end

    %% check input dimensions are consistent
    P                   = size(pos,2);
    Q                   = size(query,2);
    % check input dimensions are consistent
    assert(size(pos  ,1) == obj.inputDimension, 'pos must be %d x P', obj.inputDimension);
    assert(size(query,1) == obj.inputDimension, 'query must be %d x Q', obj.inputDimension);
    % particle cloud data must be right size
    assert(size(vel,1) == obj.spatialDimension, 'vel must be %d x P', obj.spatialDimension);
    assert(size(vel,2) == P, 'vel must contain the same number of inputs as pos');
    % check whether acceleration data should be used for regression
    UseAcceleration    = ~isempty(acc);
    if UseAcceleration
        assert(size(acc,1) == obj.spatialDimension, 'acc must be %d x P', obj.spatialDimension);
        assert(size(acc,2) == P, 'acc must contain the same number of inputs as pos');
    end
    
    %% switch between algorithms for prediction
    if strcmpi(algorithm, 'Exact')
        out = obj.predictExact(query, pos, vel, acc, varargin{:});
    elseif strcmpi(algorithm, 'PoE')
        % PoE does not support acceleration input
        out = obj.predictPoE(query, pos, vel, varargin{:});
    elseif strcmpi(algorithm, 'MAP')
        out = obj.predictMAP(query, pos, vel, acc, varargin{:});
    else
        error('unknown algorithm specified');
    end
end