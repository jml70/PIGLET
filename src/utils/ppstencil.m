function [pos, vel, acc] = ppstencil(tfit, teval, order)
    % produce a filter stencil which generates
    %   dx/dt       = vel * x
    %   d^2/dt^2    = acc * x
    % using a Lagrange interpolating polynomial
    % 
    % Input:
    %   tfit   (1,N) time axis of trajectory
    %   teval  (1,M) time at which to evaluate polynomial fit
    %   order  (1,1) polynomial fit order
    % Output:
    %   pos    (M,N) stencil to evaluate position at times teval(m) 
    %                from data at times tfit(n)
    %   vel    (M,N) stencil to evaluate velocity from fit
    %   acc    (M,N) stencil to evaluate acceleration from fit
    arguments
        tfit  (1,:)
        teval (1,:) = tfit
        order (1,1) = length(tfit)-1 % lowest order interpolating polynomial
    end

    n_fit   = length(tfit);
    n_eval  = length(teval);
    pos     = zeros(n_eval, n_fit);
    vel     = zeros(n_eval, n_fit);
    acc     = zeros(n_eval, n_fit);         

    for i = 1 : n_fit
        x       = zeros(1,n_fit);
        x(i)    = 1;
        pp      = polyfit(tfit, x, order);
        pp_dt   = polyder(pp);
        pp_dtdt = polyder(pp_dt);

        pos(:,i)= polyval(pp, teval);
        vel(:,i)= polyval(pp_dt, teval);
        acc(:,i)= polyval(pp_dtdt, teval);
    end
end

