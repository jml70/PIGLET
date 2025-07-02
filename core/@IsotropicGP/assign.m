function assign(obj, rvec, RLL, RNN, m, n)
    % assign(RLL, RNN, m, n)
    % 
    % assign two-point correlation function to specified data
    % Input:
    %   rvec        (1,n_r) location of where structure functions are evaluated
    %   RLL         (1,n_r) longitudinal correlation function
    %   RNN         (1,n_r) transverse correlation function
    %   m           (1,1)   index of first timestep
    %   n           (1,1)   index of second timestep
    arguments
        obj     (1,1)       IsotropicGP
        rvec    (1,:)       double
        RLL     (1,:)       double
        RNN     (1,:)       double
        m       (1,1)       double {mustBePositive,mustBeInteger}
        n       (1,1)       double {mustBePositive,mustBeInteger}
    end
    assert(length(RLL) == obj.n_r, 'longitudinal correlation function RLL must be (1,%d)', obj.n_r);
    assert(length(RNN) == obj.n_r, 'transverse correlation function RNN must be (1,%d)', obj.n_r);
    assert(m <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', n, obj.featureDimension);

    %% get index of correlation function
    ip          = obj.pairmap(m,n);

    %% evaluate longitudinal and transverse basis
    KLL         = obj.sincbasis(rvec, 0); % n_r x n_theta
    KNN         = 1/2*(KLL + obj.cosinebasis(rvec,0)); % n_r x n_theta
    
    %% solve for the hyperparameters with least squares optimisation
    % subject to the condition that theta>0
    % residual  = (RLL - KLL*theta)^2 + 2*(RNN + KNN*theta)^2
    assert(obj.n_covar==1,'only single time correlation supported')
    % solve
    obj.theta_U = lsqnonneg([KLL; KNN; KNN], [RLL(:) RNN(:) RNN(:)]);
end