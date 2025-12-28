function assign(obj, rvec, RLL, RNN)
    % assign(RLL, RNN, m, n)
    % 
    % assign two-point correlation function to specified data
    % Input:
    %   rvec        (1,n_r) location of where structure functions are evaluated
    %   RLL         (1,n_r) longitudinal correlation function
    %   RNN         (1,n_r) transverse correlation function
    arguments
        obj     (1,1)       IsotropicGP
        rvec    (1,:)       double
        RLL     (1,:)       double
        RNN     (1,:)       double
    end
    assert(length(RLL) == obj.n_r, 'longitudinal correlation function RLL must be (1,%d)', obj.n_r);
    assert(length(RNN) == obj.n_r, 'transverse correlation function RNN must be (1,%d)', obj.n_r);
    assert(obj.timeDimension == false, 'only single time correlation is supported');

    %% evaluate longitudinal and transverse basis
    [KLL, KNN]  = obj.kernelBasis(rvec);

    %% solve for the hyperparameters with least squares optimisation
    % we solve the non-negative least squares problem    
    % residual  = (RLL - KLL*theta)^2 + 2*(RNN + KNN*theta)^2
    % solve
    obj.theta_U = lsqnonneg([KLL; KNN; KNN], [RLL(:) RNN(:) RNN(:)]);

    %% pre-evaluate correlation function on r_edges
    [obj.RLL, obj.RNN] = obj.correlation(obj.r_edges, 0, 'Approximate', false);
end