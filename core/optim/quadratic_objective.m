function [f, grad, hess] = quadratic_objective(x, CtC, CtY)
    % QUADRATIC_OBJECTIVE Evaluates a quadratic objective function and its derivatives.
    %
    %   [F, GRAD, HESS] = QUADRATIC_OBJECTIVE(X, CtC, CtY) computes the 
    %   objective function value, gradient, and (optionally) the Hessian 
    %   for a quadratic optimization problem.
    %
    %   INPUTS:
    %       X    - (:,1) column vector, the optimization variable.
    %       CtC  - (:,:) double matrix, the normal matrix for each variable.
    %       CtY  - (:,1) double column vector, the observation vector for each variable.
    %
    %   OUTPUTS:
    %       F    - Scalar, the value of the quadratic objective function:
    %              F = x' * (CtC + CtC')/2 * x - 2 * x' * CtY
    %       GRAD - (:,1) column vector, the gradient of the objective function:
    %              GRAD = (CtC + CtC') * x - 2 * CtY
    %       HESS - (:,:) double matrix, the Hessian of the objective function
    %              (optional output, only computed if requested):
    %              HESS = CtC + CtC'
    %
    %   This function is useful for optimization routines that require
    %   function value, gradient, and Hessian evaluations.

    arguments
        x         (:,1)             % optimisation variable
        CtC       (:,:)   double    % normal matrix for each timestep
        CtY       (:,1)   double    % observation vector for each timestep
    end

    %% evaluate residual
    Sx          = 1/2*(CtC + CtC')*x;
    f           = dot(x, Sx - 2*CtY, 1);
    grad        = 2*Sx - 2*CtY;
    if nargout > 2
        hess    = CtC + CtC'; % optional Hessian output for trust-region algorithm
    end
end