"""User-defined operators for symbolic optimization problems.

This module allows you to define custom operators that extend the built-in 
operators available in cvxlab. Custom operators are automatically registered 
when this module is imported, ready to be used as symbolic operators in defining
symbolic problems.

Usage
-----
Simply define the custom operators as standard functions in this file. 
The operator can be used in defining symbolic problem expressions simply by
writing its name followed by parentheses containing the required arguments (defined 
as problems variables).

Function definition guidelines
------------------------------

1. Use clear, descriptive function names
2. Include comprehensive docstrings with Args, Returns, and Raises sections
3. Accept cvxpy Parameters, Constants, or Expressions as inputs
4. Return cvxpy Parameters, Constants, or Expressions as outputs
5. Include type hints for better code clarity
6. Validate input types and values with appropriate error handling
7. Use numpy for numerical computations on parameter values


Import required libraries
-------------------------
Make sure to import necessary libraries at the top of this file (already required
by cvxlab): numpy and cvxpy are commonly used, but you can import others as needed.

For more examples, refer to:
    cvxlab/support/util_operators.py


Example - 'power' operator
--------------------------

Example implementation::

    import numpy as np
    import cvxpy as cp

    def power(
            base: cp.Parameter | cp.Expression,
            exponent: cp.Parameter | cp.Expression,
    ) -> cp.Parameter:
        '''Calculate the element-wise power of a matrix or scalar.

        This funciton calculates the element-wise power of the base, provided an 
        exponent. Either base or exponent can be a scalar.

        Args:
            base (cp.Parameter | cp.Expression): The base for the power operation. 
                The corresponding value can be a scalar or a 1-D numpy array.
            exponent (cp.Parameter | cp.Expression): The exponent for the power 
                operation. The corresponding value can be a scalar or a 1-D numpy array.

        Returns:
            cp.Parameter: A new parameter with the same shape as the input parameters, 
                containing the result of the power operation.

        Raises:
            ValueError: If the base and exponent do not have the same shape and 
                neither is a scalar.
        '''
        if base.shape != exponent.shape:
            if base.is_scalar() or exponent.is_scalar():
                pass
            else:
                raise ValueError(
                    "Base and exponent must have the same shape. In case of "
                    "different shapes, one must be a scalar. "
                    f"Shapes -> base: {base.shape}, exponent: {exponent.shape}.")

        base_val: np.ndarray = base.value
        exponent_val: np.ndarray = exponent.value

        power = np.power(base_val, exponent_val)
        return cp.Parameter(shape=power.shape, value=power)
"""
import numpy as np
import cvxpy as cp


# Define your custom operators below
# -----------------------------------


def sum_df(
    modelled_years: cp.Parameter | cp.Constant | cp.Expression,
    tech_lifetime: cp.Parameter,
    discount_rate: cp.Parameter,
) -> cp.Parameter:
    """Compute sum of the discount factors for an array of investment years.

    For each year y in modelled_years, sums (1 + dr)**(-y) from k (investment year) to k + tech_lifetime - 1.
    This represents cumulative discount factors over a horizon.

    Args:
        modelled_years (cp.Parameter | cp.Constant | cp.Expression): Array of modelling years.
        tech_lifetime (cp.Parameter): Scalar horizon length.
        discount_rate (cp.Parameter): Scalar discount rate.

    Returns:
        cp.Parameter: Array of discounted sums, same length as modelled_years.

    Raises:
        TypeError: If inputs are not CVXPY Parameter/Constant.
        ValueError: If values are None, shapes are invalid, or inputs aren't numeric/scalar as expected.
    """
    # Type checks
    if not isinstance(modelled_years, (cp.Parameter, cp.Constant, cp.Expression)):
        raise TypeError("modelled_years must be a cvxpy Parameter or Constant.")
    if not isinstance(tech_lifetime, (cp.Parameter)) or \
       not isinstance(discount_rate, (cp.Parameter)):
        raise TypeError("tech_lifetime and discount_rate must be cvxpy Parameter.")

    # Extract values
    inv_y: np.ndarray = modelled_years.value
    lt: np.ndarray = tech_lifetime.value
    dr: np.ndarray = discount_rate.value

    # Value checks
    if inv_y is None or lt is None or dr is None:
        raise ValueError("Values assigned to modelled_years, tech_lifetime, and discount_rate cannot be None.")
    
    # Shape checks (assume inv_y is 1D vector, tech_lifetime and dr are scalars)
    if not len(dr) == 1:
        raise ValueError(
            f"Discount rate must be a scalar. Passed shape: '{dr.shape}'.")

    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    if not 1 in inv_y.shape:
        raise ValueError(
            f"Modelled years must be a vector. Passed dimension: '{inv_y.shape}'.")
        
    # If inv_y is a row vector, convert to column vector
    if inv_y.shape[1] != 1:
        inv_y = inv_y.T
    
    # Extract scalars
    dr = float(dr[0][0])
    lt = int(lt[0][0])
    period_length = inv_y.size

    # Summation of discount factors from the investment year k to the end of the lifetime
    SUM_DISC = np.zeros(period_length)
    SUM_DISC = np.expand_dims(SUM_DISC, axis=1)
    
    inv_y = inv_y.astype(int)
    for k_idx, k in enumerate(inv_y[:,0]):
        for y in range(k, k + lt):
            SUM_DISC[k_idx,0] += (1 + dr) ** (-y)

    # Return as CVXPY Parameter
    return cp.Parameter(shape=SUM_DISC.shape, value=SUM_DISC)


# -----------------------------------


def yrem(
    modelled_years: cp.Parameter | cp.Constant | cp.Expression,
    time_of_construction: cp.Parameter | cp.Expression,
    tech_lifetime: cp.Parameter,
) -> cp.Parameter:
    """Compute the remaining lifetime years of asset which investment occurs at year k.

    For each year y in modelled_years, remaining_years = (k + TOC + LT - 1) - length(modelled_years)
    With k = investment year
         TOC = time of construction
         LT = technical lifetime
    With remaining_years = 0 if the tech lifetime expires before the end of horizon

    Args:
        modelled_years (cp.Parameter | cp.Constant | cp.Expression): Array of modelling years.
        time_of_construction (cp.Parameter | cp.Expression): Scalar time of construction.
        tech_lifetime (cp.Parameter): Scalar horizon length.

    Returns:
        cp.Parameter: Array of remaining years, same length as modelled_years.

    Raises:
        TypeError: If inputs are not CVXPY Parameter/Constant.
        ValueError: If values are None, shapes are invalid, or inputs aren't numeric/scalar as expected.
    """
    # Type checks
    if not isinstance(modelled_years, (cp.Parameter, cp.Constant, cp.Expression)):
        raise TypeError("modelled_years must be a cvxpy Parameter or Constant.")
    if not isinstance(time_of_construction, (cp.Parameter, cp.Expression)):
        raise TypeError("time_of_construction must be a cvxpy Parameter or Constant.")
    if not isinstance(tech_lifetime, (cp.Parameter)):
        raise TypeError("tech_lifetime must be cvxpy Parameter.")

    # Extract values
    inv_y: np.ndarray = modelled_years.value
    toc: np.ndarray = time_of_construction.value
    lt: np.ndarray = tech_lifetime.value

    # Value checks
    if inv_y is None or lt is None or toc is None:
        raise ValueError("Values assigned to modelled_years, tech_lifetime, and time_of_construction cannot be None.")
    
    # Shape checks (assume inv_y is vector, tech_lifetime and toc are scalars)
    if not len(toc) == 1:
        raise ValueError(
            f"Time of construction must be a scalar. Passed dimension: '{len(toc)}'.")
    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    if not 1 in inv_y.shape:
        raise ValueError(
            f"Modelled years must be a vector. Passed dimension: '{inv_y.shape}'.")
        
    # If inv_y is a row vector, convert to column vector
    if inv_y.shape[1] != 1:
        inv_y = inv_y.T
    
    # Extract scalars
    toc = int(toc[0][0])
    lt = int(lt[0][0])
    period_length = inv_y.size

    # Summation of discount factors from the investment year k to the end of the lifetime
    remaining_y = np.zeros(period_length)
    remaining_y = np.expand_dims(remaining_y, axis=1)
    
    inv_y = inv_y.astype(int)
    for k_idx, k in enumerate(inv_y[:,0]):
        if (k + toc + lt - 1) < period_length:
            continue
        else:
            remaining_y[k_idx,0] = (k + toc + lt - 1) - period_length
            # Replace Y_r>lt with lt to avoid salvage value factors >1 (triggering negative actualized inv costs)
            if remaining_y[k_idx,0] > lt:
                remaining_y[k_idx,0] = lt

    # Return as CVXPY Parameter
    return cp.Parameter(shape=remaining_y.shape, value=remaining_y)

# -----------------------------------


def svf_TIMES(
    remaining_years: cp.Parameter | cp.Expression,
    tech_lifetime: cp.Parameter,
    discount_rate: cp.Parameter,
) -> cp.Parameter:
    """Compute the salvage value factor (svf) for each k investment year.

    For each investment year, computes [(1 + dr)**(remaining_years) -1]/[(1 + dr)**(tech_lifetime) -1]
    With dr = discount_rate.
    If remaining_years = 0, svf = 0. 
    If discount_rate = 0, svf = remaining_years / tech_lifetime.
    

    Args:
        remaining_years (cp.Parameter | cp.Expression): Array of remaining years of useful lifetime.
        tech_lifetime (cp.Parameter): Scalar technology lifetime.
        discount_rate (cp.Parameter): Scalar discount rate.

    Returns:
        cp.Parameter: Array of salvage factors, same length as remaining_years.

    Raises:
        TypeError: If inputs are not CVXPY Parameter/Constant.
        ValueError: If values are None, shapes are invalid, or inputs aren't numeric/scalar as expected.
    """
    # Type checks
    if not isinstance(remaining_years, (cp.Parameter, cp.Expression)):
        raise TypeError("remaining_years must be a cvxpy Parameter or Expression.")
    if not isinstance(tech_lifetime, (cp.Parameter)) or \
       not isinstance(discount_rate, (cp.Parameter)):
        raise TypeError("tech_lifetime and discount_rate must be cvxpy Parameter.")

    # Extract values
    Y_r: np.ndarray = remaining_years.value
    lt: np.ndarray = tech_lifetime.value
    dr: np.ndarray = discount_rate.value

    # Value checks
    if Y_r is None or lt is None or dr is None:
        raise ValueError("Values assigned to modelled_years, tech_lifetime, and discount_rate cannot be None.")
    if lt <= 0 or dr < 0:
        raise ValueError("tech_lifetime must be positive and discount_rate cannot be negative.")
    
    # Shape checks (assume Y_r vector, tech_lifetime and dr are scalars)
    if not len(dr) == 1:
        raise ValueError(
            f"Discount rate must be a scalar. Passed shape: '{dr.shape}'.")

    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    if not 1 in Y_r.shape:
        raise ValueError(
            f"Modelled years must be a vector. Passed dimension: '{Y_r.shape}'.")
        
    # If Y_r is a row vector, convert to column vector
    if Y_r.shape[1] != 1:
        Y_r = Y_r.T

    # Extract scalars
    dr = float(dr[0][0])
    lt = int(lt[0][0])
    period_length = Y_r.size

    # Summation of discount factors from the investment year k to the end of the lifetime
    svf = np.zeros(period_length)
    svf = np.expand_dims(svf, axis=1)
    
    if dr == 0:
        svf = Y_r / lt
    else:
        svf_denom = (1 + dr)**(lt) - 1
        svf_numer = (1 + dr)**(Y_r) - 1
        svf = svf_numer / svf_denom
        
    return cp.Parameter(shape=svf.shape, value=svf)

# -----------------------------------

def svf_OSeM(
    remaining_years: cp.Parameter | cp.Expression,
    tech_lifetime: cp.Parameter,
    discount_rate: cp.Parameter,
) -> cp.Parameter:
    """Compute the OSeMOSYS-like salvage value factor (svf) for each k investment year.

    For each investment year, computes 1 - [(1 + dr)**(useful_years) -1]/[(1 + dr)**(tech_lifetime) -1]
    With dr = discount_rate.
    
    If remaining_years = 0, svf = 0. 
    Else, useful_years = tech_lifetime - remaining_years    
    If discount_rate = 0, svf = remaining_years / tech_lifetime.
    

    Args:
        remaining_years (cp.Parameter | cp.Expression): Array of remaining years of useful lifetime.
        tech_lifetime (cp.Parameter): Scalar technology lifetime.
        discount_rate (cp.Parameter): Scalar discount rate.

    Returns:
        cp.Parameter: Array of salvage factors, same length as remaining_years.

    Raises:
        TypeError: If inputs are not CVXPY Parameter/Constant.
        ValueError: If values are None, shapes are invalid, or inputs aren't numeric/scalar as expected.
    """
    # Type checks
    if not isinstance(remaining_years, (cp.Parameter, cp.Expression)):
        raise TypeError("remaining_years must be a cvxpy Parameter or Expression.")
    if not isinstance(tech_lifetime, (cp.Parameter)) or \
       not isinstance(discount_rate, (cp.Parameter)):
        raise TypeError("tech_lifetime and discount_rate must be cvxpy Parameter.")

    # Extract values
    Y_r: np.ndarray = remaining_years.value
    lt: np.ndarray = tech_lifetime.value
    dr: np.ndarray = discount_rate.value

    # Value checks
    if Y_r is None or lt is None or dr is None:
        raise ValueError("Values assigned to modelled_years, tech_lifetime, and discount_rate cannot be None.")
    if lt <= 0 or dr < 0:
        raise ValueError("tech_lifetime must be positive and discount_rate cannot be negative.")
    
    # Shape checks (assume Y_r vector, tech_lifetime and dr are scalars)
    if not len(dr) == 1:
        raise ValueError(
            f"Discount rate must be a scalar. Passed shape: '{dr.shape}'.")

    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    if not 1 in Y_r.shape:
        raise ValueError(
            f"Modelled years must be a vector. Passed dimension: '{Y_r.shape}'.")
        
    # If Y_r is a row vector, convert to column vector
    if Y_r.shape[1] != 1:
        Y_r = Y_r.T

    # Extract scalars
    dr = float(dr[0][0])
    lt = int(lt[0][0])
    period_length = Y_r.size

    # Summation of discount factors from the investment year k to the end of the lifetime
    svf = np.zeros(period_length)
    svf = np.expand_dims(svf, axis=1)
    
    # Calculate useful years
    Y_u = lt - Y_r
    if dr == 0:
        svf = Y_r / lt
    else:
        svf_denom = (1 + dr)**(lt) - 1
        svf_numer = (1 + dr)**(Y_u) - 1
        svf = 1 - svf_numer / svf_denom
        
    return cp.Parameter(shape=svf.shape, value=svf)

# -----------------------------------


def annuityBOY(
        period_length: cp.Parameter | cp.Constant,
        tech_lifetime: cp.Parameter,
        interest_rate: cp.Parameter | None,
) -> cp.Parameter:
    """Calculate the annuity factor.

    This function calculate the annuity factor, used to calculate the present 
    value of an annuity for a given period length, lifetime, and interest rate, 
    which is a series of equal payments made at regular intervals.

    Args:
        period_length (cp.Parameter): The length of the period for which the
            annuity factor is calculated.
        lifetime (cp.Parameter): The total number of periods over which the
            annuity is paid.
        interest_rate (cp.Parameter): The interest rate used to discount the
            annuity payments.

    Returns:
        cp.Parameter: The annuity factor calculated based on the input parameters.

    Raises:
        TypeError: If period_length or lifetime are not cvxpy Parameters, or if
            interest_rate is provided and is not a cvxpy Parameter.
        ValueError: If the values assigned to period_length, lifetime, or
            interest_rate are None, or if period_length or lifetime are not
            scalars, or if interest_rate is not a vector of size equal to
            period_length.
    """
    if not isinstance(period_length, (cp.Parameter, cp.Constant)) or \
            not isinstance(tech_lifetime, cp.Parameter):
        raise TypeError(
            "Period length and lifetime must be cvxpy Parameters.")

    if interest_rate is not None and not isinstance(interest_rate, cp.Parameter):
        raise TypeError("Interest rate must be a cvxpy Parameter.")

    # extract and check values from period_length and lifetime cvxpy parameters
    pl: np.ndarray = period_length.value
    lt: np.ndarray = tech_lifetime.value

    if pl is None or lt is None:
        raise ValueError(
            "Values assigned to period_length and lifetime cannot be None.")

    if not len(pl) == 1:
        raise ValueError(
            f"Period length must be a scalar. Passed shape: '{pl.shape}'.")

    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    pl = int(pl[0][0])
    lt = int(lt[0][0])

    # extract and check values from interest_rate cvxpy parameter
    if interest_rate is not None:
        ir: np.ndarray = interest_rate.value
    else:
        ir: np.ndarray = np.zeros([1, pl])

    if not 1 in ir.shape:
        raise ValueError(
            f"Interest rate must be a vector. Passed dimension: '{len(ir)}'.")

    if ir.size != pl:
        raise ValueError(
            "Interest rate vector must have size equal to period length."
            f"Passed interest rate size: '{ir.size}'; period length: '{pl}'.")

    if ir.shape[0] != 1:
        ir = ir.T

    # calculate annuity matrix
    annuity = np.zeros((pl, pl))

    for row in range(pl):
        for col in range(pl):
            if col > row:
                continue
            elif (row - col) < lt:
                if ir[0, col] == 0:
                    annuity[row, col] = 1/lt
                else:
                    _ir = ir[0, col]
                    annuity[row, col] = _ir*(1 + _ir)**(lt-1) / ((1 + _ir)**lt - 1)

    return cp.Parameter(shape=(pl, pl), value=annuity)